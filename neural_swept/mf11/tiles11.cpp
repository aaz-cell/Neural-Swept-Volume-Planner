// Constructive counterpart to atlas11.py. Union-find inside periodic heading
// tiles; boundaries retain a witness edge. No positive graph result suffices
// for release: the actual reconstructed polynomial is certified again.
#include "solid11.cpp"
#include <unordered_map>
#include <numeric>
namespace mf11 {
struct Tiles {
 static constexpr int dr[8]={-1,-1,-1,0,0,1,1,1};
 static constexpr int dc[8]={-1,0,1,-1,1,-1,0,1};
 static constexpr double tau=6.28318530717958647693;
 struct Index { int y,x,k; };
 struct Edge {int a,b,mask;};
 struct Link {int src,dest,a,b;};
 struct Visit {int pred=-2,from=-1,to=-1,cell=-1;};
 Scene&s;
 int f,k,N;
 bool screw;
 int priced=0,expanded=0,partitions=0,links=0;
 std::vector<int> bad;
 std::vector<Edge>inner;
 std::array<std::vector<Edge>,8> exits;
 std::vector<std::vector<std::pair<int,int>>> around;
 struct Parts {int total=0;std::vector<int> cls;};
 std::array<Parts,256> kinds;
 std::unordered_map<int,std::vector<Link>> crossing;
 int h,w;
 std::vector<int> env,base;
 Tiles(Scene&z,int scale,int a,bool spin):s(z),f(scale),k(a),N(f*f*k),screw(spin),bad(N),around(N),h(z.rows),w(z.cols),env(w*h,-1),base(w*h+1){}
 int key(int y,int x,int a)const{return(y*f+x)*k+(a+k)%k;}
 Index decode(int i)const{return {i/k/f,(i/k)%f,i%k};}
 Pose pos(int y,int x,int a,int cell)const{
  V p{s.r*(cell%w+double(x)/f),s.r*(cell/w+double(y)/f)};
  return {s.origin.p+s.toWorld(p),s.origin.a+a*tau/k};
 }
 Pose pose(int j,int cell)const{auto p=decode(j);return pos(p.y,p.x,p.k,cell);}
 // The origin stays between -1/f and 1 cell, so all possible contacts
 // are within one tile whenever (radius + clearance) / res < 1 - 1/f.
 // Center tile must be free. Out-of-map tiles are treated as occupied.
 void compute(){
  constexpr int side=11;
  unsigned char grid[side*side]{};
  Scene unit(s.body.data(),int(s.body.size()),s.origin,s.r,side,side,0,grid,nullptr,0);
  auto sample=[&](int y,int x,int a){
   V p{s.r*(5.+double(x)/f),s.r*(5.+double(y)/f)};
   return Pose{s.origin.p+s.toWorld(p),s.origin.a+a*tau/k};
  };
  auto mask=[&](int y,int x,int a,int u,int v,int b,int known){
   int result=known;
   const double e=(s.radius+safe+1.e-6)/s.r;
   for(int d=0;d<8;d++){
    if((result>>d)&1)continue;
    if(dc[d]>std::max(x,v)/double(f)+e||dc[d]+1<std::min(x,v)/double(f)-e||
       dr[d]>std::max(y,u)/double(f)+e||dr[d]+1<std::min(y,u)/double(f)-e)continue;
    int j=(5+dr[d])*side+5+dc[d];
    grid[j]=1;
    ++priced;
    if(!Lattice::check(unit,sample(y,x,a),sample(u,v,b)))result|=1<<d;
    grid[j]=0;
   }
   return result;
  };
  for(int i=0;i<N;i++){
   auto [y,x,a]=decode(i);
   bad[i]=mask(y,x,a,y,x,a,0);
  }
  for(int i=0;i<N;i++){
   auto [y,x,a]=decode(i);
   for(int d=0;d<=8;d++)for(int da=-1;da<=1;da++){
    if(d==8&&da!=1)continue;
    if(d<8&&!screw&&da)continue;
    int u=y+(d==8?0:dr[d]),v=x+(d==8?0:dc[d]);
    int ni=(u>=f)-(u<0),nj=(v>=f)-(v<0);
    int j=key(u-ni*f,v-nj*f,a+da);
    if(!ni&&!nj){
     if(d!=8&&i>j)continue;
     int b=mask(y,x,a,u,v,a+da,bad[i]|bad[j]);
     inner.push_back({i,j,b});
     around[i].emplace_back(j,b);around[j].emplace_back(i,b);
    }else{
     int t=0;
     while(dr[t]!=ni||dc[t]!=nj)++t;
     exits[t].push_back({i,j,mask(y,x,a,u,v,a+da,bad[i])});
    }
   }
  }
  s.count.pairs+=unit.count.pairs;s.count.poses+=unit.count.poses;
  s.count.splits+=unit.count.splits;
  s.count.depth=std::max(s.count.depth,unit.count.depth);
 }
 int split(int p){
  auto& tile=kinds[p];
  if(!tile.cls.empty())return tile.total;
  partitions++;
  std::vector<int> par(N,-1);
  auto root=[&](int i){while(par[i]>=0)i=par[i];return i;};
  for(auto e:inner)if(!(e.mask&p)){
   int a=root(e.a),b=root(e.b);
   if(a==b)continue;
   if(par[a]>par[b])std::swap(a,b);
   par[a]+=par[b];par[b]=a;
  }
  tile.cls.resize(N,-1);
  for(int i=0;i<N;i++)if(!(bad[i]&p)){
   auto j=root(i);
   if(tile.cls[j]==-1)tile.cls[j]=tile.total++;
   tile.cls[i]=tile.cls[j];
  }
  return tile.total;
 }
 const std::vector<Link>& connect(int p,int q,int d){
  int id=(p*256+q)*8+d;
  auto [ptr,fresh]=crossing.try_emplace(id);
  auto &v=ptr->second;
  if(!fresh)return v;
  for(auto e:exits[d]){
   if(e.mask&p)continue;
   int a=kinds[p].cls[e.a],b=kinds[q].cls[e.b];
   if(a<0||b<0)continue;
   bool dup=false;
   for(auto z:v)if(z.src==a&&z.dest==b){dup=true;break;}
   if(!dup)v.push_back({a,b,e.a,e.b});
  }
  links+=v.size();
  return v;
 }
 void setup(){
  for(int i=0;i<h*w;i++){
   base[i+1]=base[i];
   if(s.grid[i])continue;
   int mask=0;
   for(int d=0;d<8;d++){
    int y=i/w+dr[d],x=i%w+dc[d];
    if(y<0||x<0||y>=h||x>=w||s.grid[y*w+x])mask|=1<<d;
   }
   env[i]=mask;
   base[i+1]+=split(mask);
  }
 }
 int reconstruct(int node,int b,const std::vector<Visit>&history,Pose*out,int capacity){
  std::vector<int> fifo(N),parent(N);
  int n=0;
  while(node>=0){
   int cell=history[node].cell,p=env[cell],a=history[node].to;
   std::fill(parent.begin(),parent.end(),-1);
   fifo[0]=a;parent[a]=a;
   for(int j=0,z=1;j<z&&parent[b]<0;j++){
    int i=fifo[j];
    for(auto [to,mask]:around[i])if(!(p&mask)&&parent[to]<0){
     fifo[z++]=to;parent[to]=i;
    }
   }
   if(parent[b]<0)return -3;
   while(true){
    if(n>=capacity)return -2;
    out[n++]=pose(b,cell);
    if(b==a)break;
    b=parent[b];
   }
   b=history[node].from;node=history[node].pred;
  }
  std::reverse(out,out+n);
  return n;
 }
 int route(int src,int dst,Pose*out,int capacity,double seconds){
  auto t0=std::chrono::steady_clock::now();
  auto expired=[&](){return std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count()>seconds;};
  compute();
  if(expired())return -1;
  setup();
  if(expired())return -1;
  int center=key(f/2,f/2,0);
  auto at=[&](int z){
   if(env[z]<0||kinds[env[z]].cls[center]<0)return -1;
   return base[z]+kinds[env[z]].cls[center];
  };
  int i=at(src),goal=at(dst);
  if(i<0||goal<0)return 0;
  std::vector<Visit> seen(base.back());
  seen[i]={-1,-1,center,src};
  std::queue<int> fifo;fifo.push(i);
  while(!fifo.empty()){
   int j=fifo.front();fifo.pop();
   if(j==goal)return reconstruct(j,center,seen,out,capacity);
   if((expanded++%512)==0&&expired())return -1;
   int cell=seen[j].cell,p=env[cell];
   for(int d=0;d<8;d++){
    int y=cell/w+dr[d],x=cell%w+dc[d];
    if(y<0||x<0||y>=h||x>=w)continue;
    int k1=y*w+x,q=env[k1];
    if(q<0||base[k1]==base[k1+1])continue;
    for(auto e:connect(p,q,d))if(e.src+base[cell]==j){
     int dest=e.dest+base[k1];
     if(seen[dest].pred==-2){
      seen[dest]={j,e.a,e.b,k1};
      fifo.push(dest);
     }
    }
   }
  }
  return 0;
 }
};
}
extern "C" int tile11(Scene*s,int a,int b,int f,int k,int mixed,double seconds,Pose*out,int cap,double*info){
 if(s->discs||s->rows<=0||s->cols<=0||a<0||b<0||a>=s->rows*s->cols||b>=s->rows*s->cols||
    f<2||f%2||f>32||k<4||k>256||s->radius+safe+1e-6>=s->r*(1.-1./f))return -2;
 Tiles graph(*s,f,k,mixed);
 int n=graph.route(a,b,out,cap,seconds);
 info[0]=graph.expanded;info[1]=graph.partitions;info[2]=graph.priced;info[3]=graph.links;
 return n;
}
