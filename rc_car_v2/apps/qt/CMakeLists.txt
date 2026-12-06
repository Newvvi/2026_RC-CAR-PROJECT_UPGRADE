# rc_qt: native Qt6 Widgets front-end (Phase 2). Included from ../../CMakeLists.txt when Qt6 Widgets is found.
set(CMAKE_AUTOMOC ON)
add_executable(rc_qt main.cpp MainWindow.cpp Widgets.cpp)
target_link_libraries(rc_qt PRIVATE rc_core Qt6::Widgets)
target_compile_options(rc_qt PRIVATE -Wall -Wextra)
