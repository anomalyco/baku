// Tiny OpenVDB fixture generator for the production volume parity case.
//
// Writes one FloatGrid named "density" (fog volume) covering [-0.5, 0.5]^3
// with a smooth, slightly asymmetric cloud centered on the origin.

#include <openvdb/openvdb.h>

#include <cmath>
#include <cstdio>
#include <exception>
#include <stdexcept>

int main(int argc, char **argv)
{
  if (argc != 2) {
    std::fprintf(stderr, "usage: smoke OUTPUT.vdb\n");
    return 2;
  }
  try {
    openvdb::initialize();

    constexpr int N = 16;
    constexpr double extent = 1.0;
    constexpr double voxel = extent / N;
    constexpr double origin = -0.5;
    constexpr double radius = 0.46;

    auto grid = openvdb::FloatGrid::create(0.0f);
    grid->setName("density");
    grid->setGridClass(openvdb::GRID_FOG_VOLUME);
    grid->setSaveFloatAsHalf(false);

    auto transform = openvdb::math::Transform::createLinearTransform(voxel);
    transform->postTranslate(
        openvdb::Vec3d(origin + 0.5 * voxel, origin + 0.5 * voxel, origin + 0.5 * voxel));
    grid->setTransform(transform);

    auto accessor = grid->getAccessor();
    for (int z = 0; z < N; ++z) {
      for (int y = 0; y < N; ++y) {
        for (int x = 0; x < N; ++x) {
          const double px = origin + (x + 0.5) * voxel;
          const double py = origin + (y + 0.5) * voxel;
          const double pz = origin + (z + 0.5) * voxel;
          const double q = 1.0 - (px * px + py * py + pz * pz) / (radius * radius);
          if (q <= 0.0)
            continue;
          // Mild asymmetry preserves the centered cloud while distinguishing
          // axis/transform mistakes in volume readers.
          const double modulation =
              0.78 + 0.14 * (px / radius) + 0.08 * std::sin(6.0 * py) * std::cos(5.0 * pz);
          const double density = q * q * modulation;
          if (density > 1.0e-4)
            accessor.setValue(openvdb::Coord(x, y, z), static_cast<float>(density));
        }
      }
    }

    openvdb::GridPtrVec grids;
    grids.push_back(grid);
    openvdb::io::File file(argv[1]);
    file.write(grids);
    file.close();

    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "smoke: %s\n", error.what());
    return 1;
  }
}
