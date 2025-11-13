#include <gdcmConfigure.h>
#include <gdcmImageReader.h>
#include <gdcmTag.h>
#include <gdcmAttribute.h>

#include <opencv2/opencv.hpp>
#include <opencv2/ximgproc.hpp>

#include <iostream>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <string>

using namespace cv;
using namespace std;

// DICOM 

Mat loadDicomGray(const char* fn) {
    gdcm::ImageReader reader;
    reader.SetFileName(fn);
    if (!reader.Read()) throw runtime_error("DICOM 로드실패");

    const gdcm::Image& g = reader.GetImage();
    unsigned w = g.GetDimension(0), h = g.GetDimension(1);
    unsigned bits = g.GetPixelFormat().GetBitsAllocated();
    unsigned pixelSize = g.GetPixelFormat().GetPixelSize();

    vector<char> buf(g.GetBufferLength());
    if (!g.GetBuffer(buf.data()))
        throw runtime_error("버퍼읽기실패");

    Mat img;
    if (bits == 8) {
        img = Mat(h, w, CV_8UC1, buf.data()).clone();
        cout << "8bit" << endl;
    }
    else if (bits == 16) {
        Mat tmp(h, w, CV_16UC1, buf.data());
        double mn, mx;
        minMaxLoc(tmp, &mn, &mx);
        tmp.convertTo(img, CV_8U, 255.0 / (mx - mn), -mn * 255.0 / (mx - mn));
        cout << "16bit" << endl;
    }
    else {
        throw runtime_error("지원하지않는비트깊이: " + to_string(bits));
    }

    return img;
}

Mat loadDicomGrayCase4(const char* fn) {
    gdcm::ImageReader reader;
    reader.SetFileName(fn);
    if (!reader.Read()) throw runtime_error(string("DICOM 로드실패: ") + fn);

    const auto& imgG = reader.GetImage();
    unsigned w = imgG.GetDimension(0), h = imgG.GetDimension(1);
    unsigned bits = imgG.GetPixelFormat().GetBitsAllocated();
    bool isSigned = imgG.GetPixelFormat().GetPixelRepresentation() != 0;

    vector<char> buf(imgG.GetBufferLength());
    if (!imgG.GetBuffer(buf.data())) throw runtime_error("버퍼읽기실패");

    // HU 변환
    double slope = 1.0, intercept = 0.0;
    const auto& ds = reader.GetFile().GetDataSet();
    if (ds.FindDataElement(gdcm::Tag(0x0028, 0x1053))) {
        gdcm::Attribute<0x0028, 0x1053> a;
        a.SetFromDataElement(ds.GetDataElement(a.GetTag()));
        slope = a.GetValue();
    }
    if (ds.FindDataElement(gdcm::Tag(0x0028, 0x1052))) {
        gdcm::Attribute<0x0028, 0x1052> a;
        a.SetFromDataElement(ds.GetDataElement(a.GetTag()));
        intercept = a.GetValue();
    }

    // 뷰어윈도우 레벨읽기
    double wc = 40.0, ww = 400.0;
    if (ds.FindDataElement(gdcm::Tag(0x0028, 0x1050))) {
        gdcm::Attribute<0x0028, 0x1050> a;
        a.SetFromDataElement(ds.GetDataElement(a.GetTag()));
        wc = a.GetValue();
    }
    if (ds.FindDataElement(gdcm::Tag(0x0028, 0x1051))) {
        gdcm::Attribute<0x0028, 0x1051> a;
        a.SetFromDataElement(ds.GetDataElement(a.GetTag()));
        ww = a.GetValue();
    }

   
    Mat raw;
    if (bits == 16 && isSigned) raw = Mat(h, w, CV_16SC1, buf.data());
    else if (bits == 16) raw = Mat(h, w, CV_16UC1, buf.data());
    else if (bits == 8) raw = Mat(h, w, CV_8UC1, buf.data());
    else throw runtime_error("지원하지않는비트깊이: " + to_string(bits));

    Mat hu;
    raw.convertTo(hu, CV_32F, slope, intercept);

    double minW = wc - ww / 2.0, maxW = wc + ww / 2.0;
    Mat win;
    hu.convertTo(win, CV_8U,
        255.0 / (maxW - minW),
        -minW * 255.0 / (maxW - minW)
    );
    win.setTo(0, hu < minW);
    win.setTo(255, hu > maxW);

    return win;
}

// CLAHE
Mat applyCLAHE(const Mat& src) {
    Ptr<CLAHE> clahe = createCLAHE(2.0, Size(8, 8));
    Mat dst; clahe->apply(src, dst);
    return dst;
}

// Bilateral
Mat applyBilateral(const Mat& src) {
    Mat dst; bilateralFilter(src, dst, 9, 75, 75);
    return dst;
}

// Opening (morphological)
Mat applyOpening(const Mat& src) {
    Mat dst;
    Mat k = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(src, dst, MORPH_OPEN, k);
    return dst;
}

// Closing (morphological)
Mat applyClosing(const Mat& src) {
    Mat dst;
    Mat k = getStructuringElement(MORPH_ELLIPSE, Size(5, 5));
    morphologyEx(src, dst, MORPH_CLOSE, k);
    return dst;
}

// Flood-fill 구멍채우기
Mat fillHolesStrict(const Mat& bin) {
    // 배경(0)을뒤집어255로→inv
    Mat inv = 255 - bin;
    // 연결요소(8-연결)
    Mat label;
    int nLabels = connectedComponents(inv, label, 8, CV_32S);
    // 이미지경계에닿는지검사
    vector<bool> touchesBorder(nLabels, false);
    int rows = inv.rows, cols = inv.cols;
    for (int x = 0; x < cols; ++x) {
        touchesBorder[label.at<int>(0, x)] = true;
        touchesBorder[label.at<int>(rows - 1, x)] = true;
    }
    for (int y = 0; y < rows; ++y) {
        touchesBorder[label.at<int>(y, 0)] = true;
        touchesBorder[label.at<int>(y, cols - 1)] = true;
    }
    // 원래이진화영상복사본준비
    Mat filled = bin.clone();
    // 레이블이 경계에닿지않은 컴포넌트만255로채워줌
    for (int y = 0; y < rows; ++y) {
        const int* L = label.ptr<int>(y);
        uchar* F = filled.ptr<uchar>(y);
        for (int x = 0; x < cols; ++x) {
            int lbl = L[x];
            if (lbl > 0 && !touchesBorder[lbl]) {
                F[x] = 255;
            }
        }
    }
    return filled;
}

// Watershed 분리
Mat applyWatershed(const Mat& srcGray, const Mat& mask) {
    // 작은노이즈제거(파라미터는필요에따라조정)
    // 보통: 15 x 15
    // watershed case1:110 ~ 170 : 3 x 3 Filter
    // watershed case4:000 ~ 020 : 5 x 5 Filter
     //watershed case4:133 ~ 220 : 3 x 3 Filter
     //watershed case4:450 ~ 560 : 3 x 3 Filter
    Mat filter = getStructuringElement(MORPH_RECT, Size(11,11));
    Mat opening;
    morphologyEx(mask, opening, MORPH_OPEN, filter, Point(-1, -1), 2);

    // 확실한배경= 열림 연산으로 충분히 팽창
    Mat sureBg;
    dilate(opening, sureBg, filter, Point(-1, -1), 3);

    // Distance Transform
    Mat dist;
    distanceTransform(opening, dist, DIST_L2, 5);
    // dist 의최대값의절반을임계값으로사용
    double maxVal;
    minMaxLoc(dist, nullptr, &maxVal);
    Mat sureFg;
    threshold(dist, sureFg, 0.5 * maxVal, 255, THRESH_BINARY);
    sureFg.convertTo(sureFg, CV_8U);

    // 모르겠는영역 unknown = sureBg - sureFg
    Mat unknown;
    subtract(sureBg, sureFg, unknown);

    // 마커생성: sureFg 를레이블링→markers
    Mat markers;
    connectedComponents(sureFg, markers);
    // 배경마커를1로→전체+1
    markers += 1;
    // unknown 영역은0으로
    markers.setTo(0, unknown == 255);

    //  원본그레이→BGR 색상영상으로변환(watershed 입력용)
    Mat color;
    cvtColor(srcGray, color, COLOR_GRAY2BGR);

    //  Watershed
    watershed(color, markers);

    Mat out = Mat::zeros(markers.size(), CV_8UC1);
    out.setTo(255, markers > 1);

    return out;
}


//main -------------------------------------------------------------------------------------
int main() {
    // 1. DICOM 로드

    const int N = 270;
    const std::string dir = "Case4Dicom/";

    for (int i = 130; i < N; ++i) {

        std::ostringstream oss;
        oss << dir << "Case4_" << std::setw(3) << std::setfill('0') << i << ".dcm";
        std::string fn = oss.str();
        cout << fn.c_str() << endl;

        //case 1,2,3일 경우
        //Mat img = loadDicomGray(fn.c_str());

        //case 4일경우
        Mat img = loadDicomGrayCase4(fn.c_str());

        //imshow("원본", img);

        // 2. Morphological Gradient (경계강조)
        Mat grad;
        Mat gk = getStructuringElement(MORPH_ELLIPSE, Size(3, 3));
        morphologyEx(img, grad, MORPH_GRADIENT, gk);
        //imshow("Morphological Gradient", grad);

        // 3. 엣지보존필터
        Mat den; edgePreservingFilter(img, den, 1, 60, 0.4f);
        //imshow("EdgePreserving", den);

        // 4. Bilateral
        Mat bilat = applyBilateral(den);
        //imshow("Bilateral", bilat);

        // 5. CLAHE
        Mat clahe = applyCLAHE(bilat);
        //imshow("CLAHE", clahe);

        // 6. Median
        Mat med; medianBlur(clahe, med, 5);
        //imshow("Median", med);

        // 7. Otsu 이진화
        Mat bin;
        double thr = threshold(med, bin, 0, 255, THRESH_BINARY | THRESH_OTSU);
        cout << "Otsu thresholding = " << thr << endl;
        //imshow("Binary", bin);

        // 8. Opening
        Mat opened = applyOpening(bin);
        //imshow("Opening", opened);

        // 9. Closing 
        Mat closed = applyClosing(opened);
        //imshow("Closing", closed);

        // 10. Flood-fill hole fill
        Mat filled = fillHolesStrict(closed);
        //imshow("Filled", filled);

        // 11. 큰객체만선택
        double areaThresh = img.total() * 0.001;
        vector<vector<Point>> cnts;
        findContours(filled, cnts, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
        Mat mask = Mat::zeros(filled.size(), CV_8UC1);
        for (auto& c : cnts) {
            if (contourArea(c) > areaThresh) drawContours(mask, vector<vector<Point>>{c}, 0, Scalar(255), FILLED);
        }
        //imshow("Mask", mask);

        // 12. Watershed 분리
        Mat wshed = applyWatershed(img, mask);
        //imshow("Watershed", wshed);

        // 13. artifact 제거
        int morphSize;

        //Case1,2,3일 떄 
        //morphSize = 1;

        //Case4일 때.
        //morphSize = 10;

        //Case4이고 530 이후 사용..
        morphSize = 1;
        Mat filter = getStructuringElement(MORPH_ELLIPSE, Size(2 * morphSize + 1, 2 * morphSize + 1), Point(morphSize, morphSize));


        
        Mat eroded;
        erode(wshed, eroded, filter, Point(-1, -1), 1);

        int minSize;

        //minSize = 300;
        //Case4이고 530 이후 사용.
        minSize = 200;
        // 설정
        SimpleBlobDetector::Params params;
        params.filterByArea = true;
        params.minArea = minSize;
        auto detector = SimpleBlobDetector::create(params);

        // keypoints 검출
        vector<KeyPoint> kps;
        detector->detect(eroded, kps);

        // 검출된 키포인트로 mask 만들기
        Mat filtered = Mat::zeros(eroded.size(), CV_8U);
        for (auto& kp : kps) {
            circle(filtered, kp.pt, kp.size / 2, Scalar(255), FILLED);
        }


        //  팽창 원래 크기로 복원
        Mat cleaned;
        dilate(eroded, cleaned, filter, Point(-1, -1), 1);

        //imshow("After Morph Erode+Dilate", cleaned);



        // 13. Gaussian Blur로경계블러링
        Mat wshedBlur;
        GaussianBlur(cleaned, wshedBlur, Size(3, 3), 1.0);
        //imshow("Final Filtering", wshedBlur);

        // 14. Overlay: 분할된 결과를 빨간색으로 표현
        Mat overlay;
        cvtColor(img, overlay, COLOR_GRAY2BGR); // 원본을컬러로변환

        // 빨간색마스크만들기
        Mat redMask = Mat::zeros(img.size(), CV_8UC3);
        for (int y = 0; y < redMask.rows; ++y) {
            for (int x = 0; x < redMask.cols; ++x) {
                if (wshedBlur.at<uchar>(y, x) > 0) {
                    redMask.at<Vec3b>(y, x) = Vec3b(0, 0, 255); // RGB (opencv는반대)_ 빨간색
                }
            }
        }

        Mat finalOverlay;
        double alpha = 0.6; // 0~1 조절합시다
        addWeighted(overlay, 1.0, redMask, alpha, 0, finalOverlay);

        //imshow("Final Overlay", finalOverlay);

        std::ostringstream msk, ovl;
        msk << "Case4Mask" << std::setw(3) << std::setfill('0') << i << ".png";
        ovl << "Case4Overlay" << std::setw(3) << std::setfill('0') << i << ".png";
        imwrite(msk.str(), wshedBlur );
        imwrite(ovl.str(), finalOverlay);

    }

    waitKey(0);
    return 0;

}
