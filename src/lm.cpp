// Class conditional forward/backward token surprise with literal group subtraction.
#include <bits/stdc++.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
using namespace std;
using U=uint64_t;
U mix(U x){
 x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;
 x^=x>>27;x*=0x94d049bb133111ebULL;
 return x^(x>>31);
}
vector<U> tokens(const string&s,bool word){
 vector<U> z;
 if(word){
   U v=0;
   for(unsigned char c:s){
     if(c==0){z.push_back(mix(v));v=0;}
     else v=v*257+c+1;
   }
 }else{
    if(s.size()%4)throw runtime_error("invalid char stream");
    for(size_t i=0;i<s.size();i+=4){uint32_t cp=0;memcpy(&cp,s.data()+i,4);z.push_back(cp+1);}
 }
 return z;
}

using F=array<uint32_t,3>;
using Q=array<double,3>;
constexpr int MAXN=5;
constexpr int NFEAT=3*(6+3*16);
struct Cell{U key; F cnt;};
struct Counts{
 vector<Cell> a;
 size_t used=0,mask;
 F tot{};
 Counts(int p):a(1ULL<<p),mask(a.size()-1){}
 size_t locate(U h)const{
    size_t p=h&mask;
    while(a[p].key && a[p].key!=h)p=(p+1)&mask;
    return p;
 }
 void add(U h,int j){
    auto &r=a[locate(h)];
    if(!r.key){r.key=h;used++;}
    r.cnt[j]++;
 }
 F fetch(U h)const{return a[locate(h)].cnt;}
};
template<class Op>inline void each(const vector<U>& t,int m,Op op){
 int l=t.size();
 for(int i=0;i<l;i++){
    U key=0;int maxk=min(m,l-i);
    for(int k=0;k<maxk;k++){
        key=key*0x9e3779b97f4a7c15ULL+t[i+k]+12345;
        U h=mix(key+((U)(k+1)<<48));
        op(i,k,h?h:1);
    }
 }
}
void add(Counts& a,const vector<U>& v,int j,int m){
 a.tot[j]+=v.size();
 each(v,m,[&](int i,int k,U h){a.add(h,j);});
}
struct Order {
 Q lp{},miss{};
 double vals[3][16]={};
 double seg[3][8]={};
 void record(const Q&t,const F&c,int i,int l){
    int part=i*8/l;
    for(int j=0;j<3;j++){
        lp[j]+=t[j];miss[j]+=!c[j];
        const int k=(j+1)%3;
        double z=t[j]-t[k];auto b=vals[j];
        b[0]+=z;b[1]+=abs(z);b[2]+=(z>0.5);b[3]+=(z<-.5);
        b[4]+=min(2.,max(-2.,z));b[5]+=(z>1.5);b[6]+=(z<-1.5);
        b[7]+=z*z;
        b[8]+=z*(part==0);b[9]+=z*(part==7);
        b[10]+=z*(part<4); b[11]+=z*(part>=4);
        b[12]=max(b[12],z); b[13]=max(b[13],-z);
        seg[j][part]+=z;
    }
 }
 void finish(float*&x,int l){
    double n=max(1,l);
    for(int j=0;j<3;j++){*x++=lp[j]/n;*x++=miss[j]/n;}
    for(int j=0;j<3;j++){
        for(int q=0;q<14;q++)*x++=vals[j][q]/(q>=12?1:n);
        *x++=*max_element(seg[j],seg[j]+8)/n;
        *x++=*min_element(seg[j],seg[j]+8)/n;
    }
 }
};
void features(const Counts& a,const Counts* sub,const vector<U>& v,int m,float*x){
 int l=v.size();
 vector<array<F,MAXN>> c(l);
 each(v,m,[&](int i,int k,U h){
    auto z=a.fetch(h);if(sub){auto q=sub->fetch(h);for(int j=0;j<3;j++)z[j]-=q[j];}
    c[i][k]=z;
 });
 F tot=a.tot;
 if(sub)for(int j=0;j<3;j++)tot[j]-=sub->tot[j];
 double den=tot[0]+tot[1]+tot[2]+1.;
 Order stats[3];
 for(int i=0;i<l;i++){
    const auto &raw=c[i][0];
    double pooled=(raw[0]+raw[1]+raw[2]+.25)/den;
    Q left,right,t;
    for(int j=0;j<3;j++){
       double prior=pooled*10000.+.35;
       double prob=(raw[j]+prior)/(tot[j]+10000.);
       left[j]=right[j]=prob;t[j]=log(prob);
    }
    stats[0].record(t,raw,i,l);
    for(int k=1;k<m;k++){
       F support={};
       if(i>=k){
          const auto &pre=c[i-k][k-1],&num=c[i-k][k];
          for(int j=0;j<3;j++){
             double alpha=(m==3?7.:3.)+.35*sqrt(double(pre[j]));
             left[j]=(num[j]+alpha*left[j])/(pre[j]+alpha);
             support[j]+=num[j];
          }
       }
       if(i+k<l){
          const auto &suf=c[i+1][k-1],&num=c[i][k];
          for(int j=0;j<3;j++){
             double alpha=(m==3?7.:3.)+.35*sqrt(double(suf[j]));
             right[j]=(num[j]+alpha*right[j])/(suf[j]+alpha);
             support[j]+=num[j];
          }
       }
       if(k==m/2||k==m-1){
          for(int j=0;j<3;j++)t[j]=.5*log(left[j]*right[j]);
          stats[k==m-1?2:1].record(t,support,i,l);
       }
    }
 }
 for(auto &s:stats)s.finish(x,l);
}
int main(int argc,char**argv){
#ifdef _WIN32
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
 if(argc!=4)return 2;
 ios::sync_with_stdio(false);cin.tie(nullptr);
 bool w=string(argv[1])=="w";int m=w?3:5,train=atoi(argv[2]),power=atoi(argv[3]);
 vector<string> docs;uint32_t len;
 while(cin.read((char*)&len,4)){
   if(len>8000000)return 3;string s(len,' ');if(!cin.read(s.data(),len))return 4;docs.push_back(move(s));
 }
 if(train%3||train<3||train>(int)docs.size())return 5;
 Counts table(power);
 for(int i=0;i<train;i++){
   auto t=tokens(docs[i],w);add(table,t,i%3,m);
   if(table.used*100>table.mask*83){cerr<<"increase power"<<endl;return 7;}
 }
 cerr<<"orders="<<m<<" keys="<<table.used<<" train="<<train<<endl;
 vector<array<float,NFEAT>> out(docs.size());
 int ng=train/3;
 #pragma omp parallel for schedule(dynamic,4)
 for(int g=0;g<ng+(int)docs.size()-train;g++){
   if(g<ng){
     vector<U> v[3];size_t limit=128;
     for(int j=0;j<3;j++){v[j]=tokens(docs[3*g+j],w);limit+=v[j].size()*m;}
     int pow=8;while((1ULL<<pow)<2*limit)pow++;
     Counts sub(pow);for(int j=0;j<3;j++)add(sub,v[j],j,m);
     for(int j=0;j<3;j++)features(table,&sub,v[j],m,out[3*g+j].data());
   }else{
     int i=train+g-ng;auto v=tokens(docs[i],w);features(table,nullptr,v,m,out[i].data());
   }
 }
 cout.write((char*)out.data(),out.size()*sizeof(out[0]));return 0;
}
