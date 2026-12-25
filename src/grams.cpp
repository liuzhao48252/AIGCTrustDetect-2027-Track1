// Windows adapter. All hashing, counting and aggregation is archived code.
#ifdef _WIN32
#include <cstdio>
#include <io.h>
#include <fcntl.h>
static int amode = _setmode(_fileno(stdin),_O_BINARY);
static int bmode = _setmode(_fileno(stdout),_O_BINARY);
#endif
#include <bits/stdc++.h>
using namespace std;
struct F {uint16_t n[3];};
constexpr unsigned M=1<<25;
static F df[M];
vector<unsigned> grams(const string&s,int n){
 vector<unsigned> a; a.reserve(s.size());
 uint64_t v=0,p=1;
 for(int i=0;i<n;i++)p*=257;
 for(int i=0;i<(int)s.size();i++){
 v=v*257+(unsigned char)s[i]+1;
 if(i>=n)v-=p*((unsigned char)s[i-n]+1);
 if(i>=n-1)a.push_back((v*11400714819323198485ull)>>(64-25));
 }
 sort(a.begin(),a.end());a.erase(unique(a.begin(),a.end()),a.end());return a;
}
int main(int argc,char**argv){
 int n=atoi(argv[1]),train=atoi(argv[2]);vector<string> all;
 uint32_t len;
 while(cin.read((char*)&len,4)){string s(len,' ');cin.read(s.data(),len);all.push_back(move(s));}
 for(int i=0;i<train;i++)for(auto j:grams(all[i],n))df[j].n[i%3]++;
 vector<array<float,66>> out(all.size());
 #pragma omp parallel for schedule(dynamic,16)
 for(int i=0;i<(int)all.size();i++){
 auto a=grams(all[i],n);vector<unsigned> b[3];int k[3]={};
 if(i<train)for(int j=0;j<3;j++)if(j!=i%3)b[j]=grams(all[i-i%3+j],n);
 auto &r=out[i];
 for(auto h:a){
 int c[3],t=0;
 for(int j=0;j<3;j++){
 auto &v=b[j];while(k[j]<v.size()&&v[k[j]]<h)k[j]++;
 c[j]=df[h].n[j]-(i<train&&(i%3==j||(k[j]<v.size()&&v[k[j]]==h)));t+=c[j];
 }
 int q=t==0?0:t<4?1:t<12?2:t<60?3:t<500?4:5;
 r[11*q]++;
 for(int j=0;j<3;j++){
 double z=(c[j]-c[(j+1)%3]) / sqrt(1.+c[j]+c[(j+1)%3]);
 r[11*q+1+j]+=z;r[11*q+4+j]+=max(0.,z);r[11*q+7+j]+=(c[j]==0);
 }
 r[11*q+10]+=log(1.+t);
 }
 for(auto&x:r)x/=max(1,(int)a.size());
 }
 cout.write((char*)out.data(),out.size()*sizeof(out[0]));
}
