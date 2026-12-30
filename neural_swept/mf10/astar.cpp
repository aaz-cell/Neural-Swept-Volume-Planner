#include <algorithm>
#include <cmath>
#include <queue>
#include <vector>
using namespace std;
extern "C" int search10(const unsigned char *a, int h, int w, int s, int g,
                        int *path) {
  if (a[s] || a[g])
    return 0;
  vector<int> parent(h * w, -1);
  vector<double> dist(h * w, 1e30);
  priority_queue<pair<double, int>> heap;
  heap.emplace(0, s);
  dist[s] = 0;
  vector<bool> closed(h * w);
  while (!heap.empty()) {
    int i = heap.top().second;
    heap.pop();
    if (closed[i])
      continue;
    closed[i] = true;
    if (i == g) {
      int n = 0;
      for (; i >= 0; i = parent[i])
        path[n++] = i;
      return n;
    }
    for (int r = -1; r <= 1; r++)
      for (int c = -1; c <= 1; c++) {
        int y = i / w + r, x = i % w + c;
        if (x < 0 || x >= w || y < 0 || y >= h)
          continue;
        int j = y * w + x;
        if (a[j] || a[i + c] || a[i + r * w])
          continue;
        double t = dist[i] + hypot(r, c);
        if (t < dist[j]) {
          dist[j] = t;
          parent[j] = i;
          heap.emplace(-t - hypot(y - g / w, x - g % w), j);
        }
      }
  }
  return 0;
}
