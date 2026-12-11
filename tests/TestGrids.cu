#include "TestGrids.h"

std::shared_ptr<HADeviceGrid<Tile>> CreateTestGridHash(const std::string grid_name, const int min_level, const int max_level, const thrust::host_vector<uint32_t>& hashes)
{
    if (grid_name == "uniform")
    {
        return CreateTestGridHash<UniformGridCase>(min_level, max_level, hashes);
    }
    else if (grid_name == "center_point") {
        return CreateTestGridHash<CenterPointGridCase>(min_level, max_level, hashes);
    }
    else if (grid_name == "sphere_empty")
    {
        return CreateTestGridHash<SphereEmptyGridCase>(min_level, max_level, hashes);
    }
    else if (grid_name == "sphere_solid")
    {
        return CreateTestGridHash<SphereSolidGridCase>(min_level, max_level, hashes);
    }
    else if (grid_name == "star_empty")
    {
        return CreateTestGridHash<StarEmptyGridCase>(min_level, max_level, hashes);
    }
    else if (grid_name == "star_solid")
    {
        return CreateTestGridHash<StarSolidGridCase>(min_level, max_level, hashes);
    }
    else if (grid_name == "plate_solid")
    {
        return CreateTestGridHash<PlateSolidGridCase>(min_level, max_level, hashes);
    }
    else
    {
        ASSERT(false, "grid_name {} not supported", grid_name);
        return nullptr;
    }
}

std::shared_ptr<HADeviceGrid<Tile>> CreateTestGrid(const std::string grid_name, const int min_level, const int max_level)
{
    return CreateTestGridHash(grid_name, min_level, max_level, thrust::host_vector<uint32_t>{ 16, 16, 16, 16, 16, 16, 20, 20, 16, 16 });
}
