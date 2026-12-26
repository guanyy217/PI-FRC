// Evaluate positive envelope areas at all proposed thresholds using two monotone stacks.
#include <vector>
#include <algorithm>
#include <cmath>
using namespace std;
static inline double pos(double a,double b){
 if (a>=0 && b>=0) return (a+b)*0.5;
 if (a<=0 && b<=0) return 0.;
 double u=max(a,b);return u*u/(2.*abs(a-b));
}
static void side(int n,const double *x,const double *d,const int *idx,const double *caps,int m,int dir,double *out){
 vector<double> A(n); vector<int> stack;stack.reserve(n);
 int t=(dir==1 ? 0:m-1);
 for(int i=dir==1?0:n-1;i>=0&&i<n;i+=dir){
    while(!stack.empty()&&d[stack.back()]>=d[i])stack.pop_back();
    auto query=[&](double h,bool natural){
       if(h<=0||stack.empty())return 0.;
       int k=stack.back();
       if(!natural&&d[k]>=h){
          auto it=lower_bound(stack.begin(),stack.end(),h,[&](int u,double v){return d[u]<v;});
          if(it==stack.begin())return 0.;
          k=*(it-1);
       }
       int nxt=k+dir;
       return A[k]+dir*((x[nxt]-x[k])*(pos(d[k],d[nxt])-pos(d[k]-h,d[nxt]-h))+(x[i]-x[nxt])*h);
    };
    A[i]=query(d[i],true);
    if(t>=0&&t<m&&idx[t]==i){out[t]+=query(min(d[i],caps[t]),false);t+=dir;}
    stack.push_back(i);
 }
}
extern "C" void calc(int n,const double*x,const double*d,const int*idx,const double*caps,int m,double*out){
 side(n,x,d,idx,caps,m,1,out);side(n,x,d,idx,caps,m,-1,out);
}
