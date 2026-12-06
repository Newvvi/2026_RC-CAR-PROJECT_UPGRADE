# 사용: make            -> rc_app (메인 프로그램)
#       make tools      -> gps_check, bench
#       make test       -> 하드웨어 없이 돌아가는 논리 테스트
CXX      ?= g++
OPT      ?= -O2
CXXFLAGS ?= -std=c++17 $(OPT) -Wall -Wextra -pthread
ORT      ?= ./onnxruntime
INC      := -I$(ORT)/include -I$(ORT)/include/onnxruntime/core/session
CVFLAGS  := $(shell pkg-config --cflags opencv4)
CVLIBS   := $(shell pkg-config --libs opencv4)
LDLIBS   := -L$(ORT)/lib -lonnxruntime -Wl,-rpath,'$$ORIGIN/$(ORT)/lib' $(CVLIBS)

APP_SRC  := main.cpp Config.cpp Nmea.cpp GpsSource.cpp Vehicle.cpp HardwareDrive.cpp AiWorker.cpp Ui.cpp \
            MapManager.cpp Detector.cpp Bno055.cpp I2CDevice.cpp PwmController.cpp ServoController.cpp \
            MotorController.cpp GpioOutput.cpp TerminalInput.cpp util.cpp
APP_OBJ  := $(APP_SRC:%.cpp=build/%.o)

all: rc_app

build/%.o: %.cpp $(wildcard *.h)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(INC) $(CVFLAGS) -c $< -o $@

rc_app: $(APP_OBJ)
	$(CXX) $(CXXFLAGS) $^ -o $@ $(LDLIBS)

tools: gps_check bench

gps_check: tools/gps_check.cpp Nmea.cpp GpsSource.cpp
	$(CXX) $(CXXFLAGS) -I. $^ -o $@

bench: tools/bench.cpp Detector.cpp
	$(CXX) $(CXXFLAGS) -I. $(INC) $(CVFLAGS) $^ -o $@ $(LDLIBS)

test_logic: tests/test_logic.cpp Nmea.cpp GpsSource.cpp Vehicle.cpp
	$(CXX) $(CXXFLAGS) -I. $^ -o $@

test: test_logic
	./test_logic

clean:
	rm -rf build rc_app gps_check bench test_logic

.PHONY: all tools test clean
