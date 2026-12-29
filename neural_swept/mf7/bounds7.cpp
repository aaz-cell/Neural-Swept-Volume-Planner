#include "../mf4/world.h"
namespace four {
// Translate a power polynomial to the smaller interval before bounding its derivative.
static double localSpeed(const Segment& p,double l,double h,double R){
 C shifted=p.c;
 for(int i=1;i<=5;i++)
  for(int j=4;j>=i-1;j--)shifted.row(j)+=l*shifted.row(j+1);
 return Segment(shifted,h-l).speed(R);
}
extern "C" void gate7(Map4*m,int n,double*c,double*t,int no,double*obs,int method,double*result){
 auto &s=*m->geo->s;
 for(int i=0;i<n;i++,result+=7){
  Segment p(Eigen::Map<C>(c+18*i),t[i]);
  double upper=1e6,low=1e6;
  int count=0,deep=0,pending=0,hit=0;
  V center=xy(p.at(t[i]*.5));
  for(int j=0;j<no;j++){
   V o=Eigen::Map<V>(obs+2*j);
   double lb=(center-o).norm()-s.radius-p.v.x()*t[i]/2-1e-8;
   if(lb<.09){
    auto eval=[&](double u){
     count++;
     double d=queryPolygonSignedDistance(s.bodyPoly,body(p.at(u),o)).signed_distance;
     upper=std::min(upper,d);
     if(d<.09)hit=1;
     return d;
    };
    if(method==2){
     for(int N=2;N<=32;N*=2){
      double best=1e6;
      for(int k=0;k<N&&!hit;k++)best=std::min(best,eval((k+.5)*t[i]/N));
      if(hit)break;
      lb=std::max(lb,best-p.speed(s.radius)*t[i]/(2*N)-1e-8);
      if(lb>=.09)break;
      deep++;
     }
    }else{
     auto walk=[&](auto&&self,double l,double h,int depth)->double{
      deep=std::max(deep,depth);
      double mid=.5*(l+h),u=eval(mid);
      if(hit)return lb;
      double L=u-p.speed(s.radius)*(h-l)*.5-1e-8;
      if(method>=4&&L<.09)L=std::max(L,u-localSpeed(p,l,h,s.radius)*(h-l)*.5-1e-8);
      if(L>=.09||depth>=10)return L;
      double left=self(self,l,mid,depth+1);
      if(hit)return lb;
      return std::max(L,std::min(left,self(self,mid,h,depth+1)));
     };
     lb=std::max(lb,walk(walk,0,t[i],0));
    }
   }
   if(hit){low=-1e6;break;}
   if(lb<.09)pending=1;
   low=std::min(low,lb);
  }
  double a[]={upper,low,double(deep),double(hit),double(count),double(pending),0};
  std::copy(a,a+7,result);
 }
}
}
