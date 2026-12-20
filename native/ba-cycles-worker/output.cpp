#include "output.h"

#include <OpenColorIO/OpenColorIO.h>
#include <OpenImageIO/imageio.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

namespace OCIO = OCIO_NAMESPACE;

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace
{

std::string ocio_message(const OCIO::Exception &e) { return std::string("OCIO: ") + e.what(); }

std::string look_view(const std::string &name)
{
  const size_t pos = name.find(" - ");
  if (pos == std::string::npos) {
    return {};
  }
  return name.substr(0, pos);
}

OCIO::ConstCPUProcessorRcPtr build_display_processor(const ba::Display &display)
{
  if (!std::isfinite(display.exposure) || !std::isfinite(display.gamma)) {
    throw std::runtime_error("ba: non-finite display exposure or gamma");
  }

  try {
    OCIO::ConstConfigRcPtr config = OCIO::Config::CreateFromEnv();
    if (!config) {
      throw std::runtime_error("ba: failed to load OCIO configuration");
    }

    const char *display_name = "sRGB";
    const char *view_name = display.view.c_str();

    OCIO::ConstColorSpaceRcPtr scene_linear = config->getColorSpace(OCIO::ROLE_SCENE_LINEAR);
    if (!scene_linear) {
      throw std::runtime_error("ba: OCIO config has no scene_linear color space");
    }
    std::string from_colorspace = scene_linear->getName();

    std::string look = display.look;
    bool use_look = !look.empty() && look != "None";
    if (use_look) {
      OCIO::ConstLookRcPtr ocio_look = config->getLook(look.c_str());
      if (!ocio_look) {
        throw std::runtime_error("ba: unknown OCIO look '" + look + "'");
      }

      std::string view_filter;
      for (int i = 0; i < config->getNumLooks(); ++i) {
        const char *name = config->getLookNameByIndex(i);
        if (name && look_view(name) == view_name) {
          view_filter = view_name;
          break;
        }
      }
      const std::string this_view = look_view(look);
      const bool compatible = view_filter.empty() ? this_view.empty() : this_view == view_filter;
      if (!compatible) {
        throw std::runtime_error("ba: OCIO look '" + look + "' is not compatible with view '" +
                                 view_name + "'");
      }
    }

    OCIO::GroupTransformRcPtr group = OCIO::GroupTransform::Create();

    const float scale = (display.exposure == 0.0f) ? 1.0f : std::pow(2.0f, display.exposure);
    if (scale != 1.0f) {
      OCIO::ColorSpaceTransformRcPtr cs = OCIO::ColorSpaceTransform::Create();
      cs->setSrc(from_colorspace.c_str());
      cs->setDst(OCIO::ROLE_SCENE_LINEAR);
      group->appendTransform(cs);
      from_colorspace = OCIO::ROLE_SCENE_LINEAR;

      OCIO::MatrixTransformRcPtr matrix = OCIO::MatrixTransform::Create();
      const double m[16] = {scale, 0.0, 0.0,   0.0, 0.0, scale, 0.0, 0.0,
                            0.0,   0.0, scale, 0.0, 0.0, 0.0,   0.0, 1.0};
      matrix->setMatrix(m);
      group->appendTransform(matrix);
    }

    if (use_look) {
      const char *look_output = OCIO::LookTransform::GetLooksResultColorSpace(
          config, config->getCurrentContext(), look.c_str());
      if (look_output == nullptr || look_output[0] == '\0') {
        throw std::runtime_error("ba: OCIO look '" + look + "' has no result color space");
      }

      OCIO::LookTransformRcPtr lt = OCIO::LookTransform::Create();
      lt->setSrc(from_colorspace.c_str());

      const char *view_colorspace_name =
          config->getDisplayViewColorSpaceName(display_name, view_name);
      OCIO::ConstColorSpaceRcPtr view_colorspace =
          (view_colorspace_name != nullptr) ? config->getColorSpace(view_colorspace_name) : nullptr;
      if (view_colorspace && view_colorspace->isData()) {
        lt->setDst(from_colorspace.c_str());
      } else {
        lt->setDst(look_output);
        from_colorspace = look_output;
      }
      lt->setLooks(look.c_str());
      group->appendTransform(lt);
    }

    OCIO::DisplayViewTransformRcPtr dvt = OCIO::DisplayViewTransform::Create();
    dvt->setSrc(from_colorspace.c_str());
    dvt->setLooksBypass(use_look);
    dvt->setView(view_name);
    dvt->setDisplay(display_name);
    group->appendTransform(dvt);

    const float exponent =
        (display.gamma == 1.0f) ? 1.0f : 1.0f / std::fmax(FLT_EPSILON, display.gamma);
    if (exponent != 1.0f) {
      OCIO::ExponentTransformRcPtr et = OCIO::ExponentTransform::Create();
      const double value[4] = {exponent, exponent, exponent, 1.0};
      et->setValue(value);
      group->appendTransform(et);
    }

    OCIO::ConstProcessorRcPtr processor = config->getProcessor(group);
    if (!processor) {
      throw std::runtime_error("ba: failed to create OCIO display processor");
    }
    OCIO::ConstCPUProcessorRcPtr cpu = processor->getDefaultCPUProcessor();
    if (!cpu) {
      throw std::runtime_error("ba: failed to create OCIO CPU processor");
    }
    return cpu;
  } catch (const OCIO::Exception &e) {
    throw std::runtime_error(ocio_message(e));
  }
}

OCIO::ConstCPUProcessorRcPtr cached_display_processor(const ba::Display &display)
{
  thread_local ba::Display current;
  thread_local OCIO::ConstCPUProcessorRcPtr cpu;
  if (!cpu || current.exposure != display.exposure || current.gamma != display.gamma ||
      current.look != display.look || current.view != display.view) {
    cpu = build_display_processor(display);
    current = display;
  }
  return cpu;
}

unsigned char to_uchar(float val)
{
  if (!std::isfinite(val))
    throw std::runtime_error("nonfinite display value");
  return static_cast<unsigned char>(
      (val <= 0.0f) ? 0 : ((val > (1.0f - 0.5f / 255.0f)) ? 255 : ((255.0f * val) + 0.5f)));
}

void transform_row(const float *src, float *row, unsigned char *bytes, int width,
                   const OCIO::ConstCPUProcessorRcPtr &cpu, const ba::Display &display)
{
  const size_t count = static_cast<size_t>(width) * 4u;
  for (size_t i = 0; i < count; i += 4) {
    const float alpha = src[i + 3];
    std::copy_n(src + i, 3, row + i);
    if (!display.curves.empty())
      display.apply_curves(row + i);
    if (alpha != 0.0f && alpha != 1.0f) {
      const float inv = 1.0f / alpha;
      row[i + 0] *= inv;
      row[i + 1] *= inv;
      row[i + 2] *= inv;
    }
    row[i + 3] = alpha;
  }

  try {
    cpu->apply(OCIO::PackedImageDesc(row, width, 1, 4));
  } catch (const OCIO::Exception &e) {
    throw std::runtime_error(ocio_message(e));
  }

  for (size_t i = 0; i < count; i += 4) {
    const float alpha = row[i + 3];
    if (alpha != 0.0f && alpha != 1.0f) {
      row[i + 0] *= alpha;
      row[i + 1] *= alpha;
      row[i + 2] *= alpha;
    }

    if (alpha == 0.0f || alpha == 1.0f) {
      bytes[i + 0] = to_uchar(row[i + 0]);
      bytes[i + 1] = to_uchar(row[i + 1]);
      bytes[i + 2] = to_uchar(row[i + 2]);
    } else {
      const float inv = 1.0f / alpha;
      bytes[i + 0] = to_uchar(row[i + 0] * inv);
      bytes[i + 1] = to_uchar(row[i + 1] * inv);
      bytes[i + 2] = to_uchar(row[i + 2] * inv);
    }
    bytes[i + 3] = to_uchar(alpha);
  }
}

void write_exr(const std::vector<float> &rgba, int width, int height, const std::string &path)
{
  OIIO::ImageOutput::unique_ptr out = OIIO::ImageOutput::create(path);
  if (!out) {
    throw std::runtime_error("ba: cannot create EXR output for '" + path + "'");
  }

  OIIO::ImageSpec spec(width, height, 4, OIIO::TypeDesc::FLOAT);
  spec.channelnames = {"R", "G", "B", "A"};
  spec.attribute("colorInteropID", "lin_rec709_scene");
  if (!out->open(path, spec)) {
    throw std::runtime_error("ba: cannot open EXR output '" + path + "': " + out->geterror());
  }

  for (int y = 0; y < height; ++y) {
    const float *row = rgba.data() + size_t(height - 1 - y) * size_t(width) * 4u;
    if (!out->write_scanlines(y, y + 1, 0, OIIO::TypeDesc::FLOAT, row)) {
      throw std::runtime_error("ba: cannot write EXR output '" + path + "': " + out->geterror());
    }
  }
  if (!out->close()) {
    throw std::runtime_error("ba: cannot close EXR output '" + path + "': " + out->geterror());
  }
}

void write_named_exr_impl(int width, int height, const std::string &path,
                          const std::vector<std::string> &channel_names,
                          const std::vector<ba::NamedExrChannel> &channels)
{
  const int num_channels = static_cast<int>(channels.size());
  OIIO::ImageOutput::unique_ptr out = OIIO::ImageOutput::create(path);
  if (!out) {
    throw std::runtime_error("ba: cannot create EXR output for '" + path + "'");
  }

  OIIO::ImageSpec spec(width, height, num_channels, OIIO::TypeDesc::FLOAT);
  spec.channelnames = channel_names;
  spec.attribute("colorInteropID", "lin_rec709_scene");
  if (!out->open(path, spec)) {
    throw std::runtime_error("ba: cannot open EXR output '" + path + "': " + out->geterror());
  }

  std::vector<float> row(size_t(width) * size_t(num_channels));
  for (int y = 0; y < height; ++y) {
    float *dst = row.data();
    const size_t source_row = size_t(height - 1 - y) * size_t(width);
    for (int x = 0; x < width; ++x) {
      const size_t pixel = source_row + size_t(x);
      for (const auto &channel : channels) {
        *dst++ = channel.pixels[pixel * size_t(channel.stride) + size_t(channel.offset)];
      }
    }
    if (!out->write_scanlines(y, y + 1, 0, OIIO::TypeDesc::FLOAT, row.data())) {
      throw std::runtime_error("ba: cannot write EXR output '" + path + "': " + out->geterror());
    }
  }
  if (!out->close()) {
    throw std::runtime_error("ba: cannot close EXR output '" + path + "': " + out->geterror());
  }
}

void write_png(const std::vector<float> &rgba, int width, int height, const ba::Display &display,
               const std::string &path)
{
  OCIO::ConstCPUProcessorRcPtr cpu = cached_display_processor(display);

  OIIO::ImageOutput::unique_ptr out = OIIO::ImageOutput::create(path);
  if (!out) {
    throw std::runtime_error("ba: cannot create PNG output for '" + path + "'");
  }

  OIIO::ImageSpec spec(width, height, 4, OIIO::TypeDesc::UINT8);
  spec.channelnames = {"R", "G", "B", "A"};
  spec.attribute("oiio:UnassociatedAlpha", 1);
  if (!out->open(path, spec)) {
    throw std::runtime_error("ba: cannot open PNG output '" + path + "': " + out->geterror());
  }

  std::vector<float> row(static_cast<size_t>(width) * 4u);
  std::vector<unsigned char> bytes(static_cast<size_t>(width) * 4u);

  for (int y = 0; y < height; ++y) {
    const float *src = rgba.data() + size_t(height - 1 - y) * size_t(width) * 4u;
    transform_row(src, row.data(), bytes.data(), width, cpu, display);

    if (!out->write_scanlines(y, y + 1, 0, OIIO::TypeDesc::UINT8, bytes.data())) {
      throw std::runtime_error("ba: cannot write PNG output '" + path + "': " + out->geterror());
    }
  }
  if (!out->close()) {
    throw std::runtime_error("ba: cannot close PNG output '" + path + "': " + out->geterror());
  }
}

} // namespace

namespace ba
{

float DisplayCurve::evaluate(float x) const
{
  if (!std::isfinite(x))
    throw std::runtime_error("nonfinite display input");
  if (x <= low)
    return table.front() + (x - low) * left;
  if (x >= high)
    return table.back() + (x - high) * right;
  const float t = (x - low) * (256.0f / (high - low));
  const int i = std::min(int(t), 255);
  return std::lerp(table[i], table[i + 1], t - float(i));
}

void Display::apply_curves(float *pixel) const
{
  for (size_t i = 0; i < 3; ++i)
    pixel[i] = (pixel[i] - curves[i].black) * curves[i].multiplier;
  if (film_like) {
    // Film-like tone applies only the composite curve, preserving hue.
    const float lo = std::min({pixel[0], pixel[1], pixel[2]});
    const float hi = std::max({pixel[0], pixel[1], pixel[2]});
    const float a = curves[0].evaluate(lo), b = curves[0].evaluate(hi);
    for (int i = 0; i < 3; ++i)
      pixel[i] = hi == lo ? a : std::lerp(a, b, (pixel[i] - lo) / (hi - lo));
  } else {
    for (size_t i = 0; i < 3; ++i)
      pixel[i] = curves[i].evaluate(pixel[i]);
  }
}

void validate_display(const Display &display) { cached_display_processor(display); }

void convert_frame(const std::vector<float> &rgba, int width, int height, const Display &display,
                   float *linear, unsigned char *pixels)
{
  if (width <= 0 || height <= 0) {
    throw std::runtime_error("ba: invalid image dimensions");
  }
  const size_t expected = size_t(width) * size_t(height) * 4u;
  if (rgba.size() != expected) {
    throw std::runtime_error("ba: RGBA buffer size does not match dimensions");
  }
  if (!linear || !pixels) {
    throw std::runtime_error("ba: null output buffer");
  }

  OCIO::ConstCPUProcessorRcPtr cpu = cached_display_processor(display);
  const int row_values = width * 4;
  const size_t row_bytes = static_cast<size_t>(row_values);

  tbb::parallel_for(
      tbb::blocked_range<int>(0, height, 16), [&](const tbb::blocked_range<int> &range) {
        std::vector<float> row(row_bytes);
        for (int y = range.begin(); y != range.end(); ++y) {
          const float *src = rgba.data() + size_t(height - 1 - y) * static_cast<size_t>(width) * 4u;
          if (!std::all_of(src, src + row_values, [](float v) { return std::isfinite(v); })) {
            throw std::runtime_error("nonfinite scene-linear pass");
          }
          float *dst_linear = linear + size_t(y) * static_cast<size_t>(width) * 4u;
          std::copy(src, src + row_values, dst_linear);
          transform_row(src, row.data(), pixels + size_t(y) * static_cast<size_t>(width) * 4u,
                        width, cpu, display);
        }
      });
}

void write_images(const std::vector<float> &rgba, int width, int height, const Display &display,
                  const std::string &exr, const std::string &png)
{
  if (width <= 0 || height <= 0) {
    throw std::runtime_error("ba: invalid image dimensions");
  }
  const size_t expected = size_t(width) * size_t(height) * 4u;
  if (rgba.size() != expected) {
    throw std::runtime_error("ba: RGBA buffer size does not match dimensions");
  }
  if (!std::all_of(rgba.begin(), rgba.end(), [](float v) { return std::isfinite(v); }))
    throw std::runtime_error("nonfinite scene-linear pass");
  if (!exr.empty()) {
    write_exr(rgba, width, height, exr);
  }
  if (!png.empty()) {
    write_png(rgba, width, height, display, png);
  }
}


void write_named_exr(int width, int height, const std::string &path,
                     const std::vector<std::string> &channel_names,
                     const std::vector<NamedExrChannel> &channels)
{
  if (width <= 0 || height <= 0 || channel_names.empty() ||
      channel_names.size() != channels.size()) {
    throw std::runtime_error("ba: invalid named EXR channel layout");
  }
  write_named_exr_impl(width, height, path, channel_names, channels);
}

} // namespace ba
