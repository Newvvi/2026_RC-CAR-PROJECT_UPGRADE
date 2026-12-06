#include <fcntl.h>
#include <termios.h>
#include <unistd.h>

#include <iostream>
#include <stdexcept>

int main() {
    const int fd = ::open("/dev/serial0", O_RDWR | O_NOCTTY | O_CLOEXEC);

    if (fd < 0) {
        throw std::runtime_error("Failed to open UART");
    }

    termios tty{};

    if (::tcgetattr(fd, &tty) != 0) {
        ::close(fd);
        throw std::runtime_error("Failed to get UART settings");
    }

    ::cfsetispeed(&tty, B9600);
    ::cfsetospeed(&tty, B9600);

    tty.c_cflag &= ~PARENB;
    tty.c_cflag &= ~CSTOPB;
    tty.c_cflag &= ~CSIZE;
    tty.c_cflag |= CS8;

    tty.c_cflag |= CLOCAL | CREAD;
    tty.c_cflag &= ~CRTSCTS;

    tty.c_lflag &= ~(ICANON | ECHO | ECHOE | ISIG);
    tty.c_iflag &= ~(IXON | IXOFF | IXANY);
    tty.c_oflag &= ~OPOST;

    tty.c_cc[VMIN] = 1;
    tty.c_cc[VTIME] = 0;

    if (::tcsetattr(fd, TCSANOW, &tty) != 0) {
        ::close(fd);
        throw std::runtime_error("Failed to configure UART");
    }

    char buffer[256];

    while (true) {
        const ssize_t bytesRead = ::read(fd, buffer, sizeof(buffer));

        if (bytesRead > 0) {
            std::cout.write(buffer, bytesRead);
            std::cout.flush();
        }
    }

    ::close(fd);
    return 0;
}
