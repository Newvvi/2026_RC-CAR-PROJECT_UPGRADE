#pragma once
#include <opencv2/opencv.hpp>

#include <stdexcept>
#include <string>

std::runtime_error systemError(const std::string& message);

// 카메라 파이프라인. nv12 = 원본(ISP NV12 -> videoconvert -> BGR), bgr = ISP가 BGR을 바로 출력(변환 단계 생략)
std::string makePipeline(int width, int height, int fps);
std::string makePipelineBgr(int width, int height, int fps);

std::string timestampString();                    // 20261109_153000
std::string makePhotoFilename();                  // robot_photo_<timestamp>.jpg
