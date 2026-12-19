#pragma once

#include <string>
#include <vector>

namespace ba
{

struct Display {
  float exposure = 0.0f;
  float gamma = 1.0f;
  std::string look;
};

void validate_display(const Display &display);

void convert_frame(const std::vector<float> &rgba, int width, int height, const Display &display,
                   float *linear, unsigned char *pixels);

void write_images(const std::vector<float> &rgba, int width, int height, const Display &display,
                  const std::string &exr, const std::string &png);

} // namespace ba
