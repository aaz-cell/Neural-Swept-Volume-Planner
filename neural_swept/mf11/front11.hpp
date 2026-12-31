// A separate front-end protocol: pure translations and in-place turns on
// a heading lattice. Each edge is checked as a continuum of configurations.
namespace mf11 {
struct Lattice {
 Scene &s;
 int scale, angles;
 double angle0;
 int nr,nc,area,expanded=0,tested=0,prepriced=0;
 static constexpr double tau=6.28318530717958647693;
 static constexpr int dx[10]={1,-1,0,0,1,-1,1,-1,0,0};
 static constexpr int dy[10]={0,0,1,-1,1,1,-1,-1,0,0};
 struct Stencil{
  std::vector<std::pair<int,int>> cells;
  bool ready=false;
 };
 std::vector<Stencil> masks;
 bool use_stencils;
 Lattice(Scene&scene,int sub,int k,double yaw):s(scene),scale(sub),angles(k),angle0(yaw),
  nr((s.rows-1)*sub+1),nc((s.cols-1)*sub+1),area(nr*nc),masks(10*k*sub*sub){
  use_stencils=!s.discs&&(s.radius+.091 <1.5*s.r);
 }
 Pose pose(int row,int col,int a)const{
  V p{s.r*(col/double(scale)+.5),s.r*(row/double(scale)+.5)};
  return {s.origin.p+s.toWorld(p),angle0+a*tau/angles};
 }
 static bool check(Scene&v,Pose a,Pose b){
  Curve line;
  for(int i=0;i<6;i++)line[i]=a*(1.-i*.2)+b*(i*.2);
  AxisProof proof{v,10};
  return proof.run(line,0,0,1,0)==1;
 }
 // Translation invariance: occupancy outside this stencil is out of reach.
 // Unknown/outside cells are blocked. Precomputation is per request and timed.
 Stencil& price(int angle,int j,int ry,int rx){
  // The fractional part of a lattice origin changes which cells intersect
  // the sweep. Reuse a stencil only for exactly the same two phases.
  auto &m=masks[((angle*10+j)*scale+ry)*scale+rx];
  if(!m.ready){
   m.ready=true;
   const int w=11;
   std::array<unsigned char,w*w> grid{};
   Scene v(s.body.data(),int(s.body.size()),s.origin,s.r,w,w,0,grid.data(),nullptr,0);
   int y=5*scale+ry,x=5*scale+rx;
   Pose a=pose(y,x,angle), b=pose(y+dy[j],x+dx[j],angle+(j==8)-(j==9));
   for(int i=-2;i<=2;i++)for(int k=-2;k<=2;k++){
    int id=(i+5)*w+5+k;
    grid[id]=1;
    if(!check(v,a,b))m.cells.emplace_back(i,k);
    grid[id]=0;
   }
   prepriced+=25;
   s.count.pairs+=v.count.pairs;s.count.poses+=v.count.poses;
   s.count.splits+=v.count.splits;s.count.depth=std::max(s.count.depth,v.count.depth);
  }
  return m;
 }
 bool allows(int r,int c,int a,int j){
  ++tested;
  if(use_stencils){
   for(auto [i,k]:price(a,j,r%scale,c%scale).cells){
    int y=r/scale+i,x=c/scale+k;
    if(x<0||x>=s.cols||y<0||y>=s.rows||s.grid[y*s.cols+x])return false;
   }
   return true;
  }
  return check(s,pose(r,c,a),pose(r+dy[j],c+dx[j],a+(j==8)-(j==9)));
 }
 int search(int sy,int sx,int gy,int gx,Pose*out,int limit,double sec,double weight){
  auto tic=std::chrono::steady_clock::now();
  int start=(sy*nc+sx)*scale,goal=(gy*nc+gx)*scale;
  if(start<0||goal<0||start>=area||goal>=area||start==goal)return 0;
  std::vector<double>dist(area*angles,std::numeric_limits<double>::infinity());
  std::vector<int>prev(area*angles,-1);
  std::vector<unsigned char>closed(area*angles);
  using Node=std::pair<double,int>;
  std::priority_queue<Node>queue;
  dist[start]=0;queue.emplace(0,start);
  double h=s.r/scale,turn=std::max(.14,.7*s.radius)*tau/angles;
  while(!queue.empty()){
   int i=queue.top().second;queue.pop();
   if(closed[i])continue;
   closed[i]=1;
   if(i==goal){
    int n=0;
    for(int k=i;k!=-1;k=prev[k]){
     if(n==limit)return -2;
     out[n++]=pose(k%area/nc,k%nc,k/area);
    }
    return n;
   }
   if((++expanded&63)==0&&std::chrono::duration<double>(std::chrono::steady_clock::now()-tic).count()>sec)return -1;
   int a=i/area,r=i%area/nc,c=i%nc;
   for(int j=0;j<(angles==1?8:10);j++){
    int y=r+dy[j],x=c+dx[j];
    if(y<0||x<0||y>=nr||x>=nc)continue;
    int b=(a+(j==8)-(j==9)+angles)%angles;
    int k=b*area+y*nc+x;
    if(closed[k])continue;
    double g=dist[i]+(j>=8?turn:h*(j>=4?std::sqrt(2.):1.));
    if(g>=dist[k]-1.e-12)continue;
    if(!allows(r,c,a,j))continue;
    dist[k]=g;prev[k]=i;
    double estimate=h*std::hypot(double(gy*scale-y),double(gx*scale-x))+turn*std::min(b,angles-b);
    queue.emplace(-(g+weight*estimate),k);
   }
  }
  return 0;
 }
};
}
extern "C" int graph11(Scene*s,int sy,int sx,int gy,int gx,int scale,int angles,double yaw,Pose*out,int limit,double sec,double weight,double*info){
 if(s->rows<=0||s->cols<=0||scale<1||scale>8||angles<1||angles>128||double(s->rows)*s->cols*scale*scale*angles>5e7)return -2;
 Lattice g(*s,scale,angles,yaw);
 int n=g.search(sy,sx,gy,gx,out,limit,sec,weight);
 info[0]=g.expanded;info[1]=g.tested;info[2]=g.prepriced;
 return n;
}
