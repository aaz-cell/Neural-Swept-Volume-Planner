#pragma once
// The query-only target does not call mapping, message transport or visualization.
// SampleSet2D still records all debug point samples in a local vector.
#include <array>
#include <memory>
#include <vector>
class SDFmap;
namespace ros { struct NodeHandle {}; }
namespace pcl {
struct PointXYZI { float x,y,z,intensity; };
template<typename T> struct PointCloud { std::vector<T> points; };
}
