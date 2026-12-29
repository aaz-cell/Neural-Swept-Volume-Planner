#include "../mf4/world.h"
namespace four {
// For each segment cover every static point by a circle bound or 8 temporal balls.
extern "C" void coarse6(Map4 *m,int n,double *c,double *t,int no,double *x,double *a){
 auto &s=*m->geo->s;
 for(int i=0;i<n;i++,a+=3){
  Segment p(Eigen::Map<C>(c+18*i),t[i]);
  double low=1e6,upper=1e6,count=0;
  V mid=xy(p.at(t[i]*.5));
  for(int j=0;j<no;j++){
   V o=Eigen::Map<V>(x+2*j);
   double b=(mid-o).norm()-s.radius-p.v.x()*t[i]*.5;
   if(b<.2){
    double d=1e6;
    for(int k=0;k<8;k++){
     double y=queryPolygonSignedDistance(s.bodyPoly,body(p.at((k+.5)*t[i]/8),o)).signed_distance;
     d=std::min(d,y);count++;
    }
    upper=std::min(upper,d);
    b=std::max(b,d-p.speed(s.radius)*t[i]/16);
   }
   low=std::min(low,b);
  }
  a[0]=low-1e-8;a[1]=upper;a[2]=count;
 }
}
extern "C" double witness6(Map4 *m,double *c,double T,double u,double *x){
 Segment p(Eigen::Map<C>(c),T);
 return queryPolygonSignedDistance(m->geo->s->bodyPoly,body(p.at(u),Eigen::Map<V>(x))).signed_distance;
}
}
