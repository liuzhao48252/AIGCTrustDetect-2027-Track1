// Training-only matched edit analysis. Inference needs no partner and no source metadata.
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


using F=array<uint32_t,5>; // H, G, R, unmatched H, unmatched R
using Edit=vector<unsigned char>;
constexpr int NB=48, NF=6, W=15, NFEAT=NB*NF*W;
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
 void add(U h,int j,int edit){
    auto &r=a[locate(h)];
    if(!r.key){r.key=h;used++;}
    r.cnt[j]++; if(edit&&j!=1)r.cnt[j==0?3:4]++;
 }
 F fetch(U h)const{return a[locate(h)].cnt;}
};

// Exact token LCS with deterministic tie breaking. 1 marks losses/insertions.
pair<Edit,Edit> flags(const vector<U>&a,const vector<U>&b){
    size_t n=a.size(),m=b.size();
    if(n*m>500000000ULL)throw runtime_error("unusually long matched originals");
    vector<unsigned char> d(n*m);vector<int> p(m+1),q(m+1);
    for(size_t i=1;i<=n;i++){
        auto row=d.data()+(i-1)*m;
        for(size_t j=1;j<=m;j++){
            if(a[i-1]==b[j-1]){q[j]=p[j-1]+1;row[j-1]=2;}
            else if(p[j]>=q[j-1]){q[j]=p[j];row[j-1]=1;}
            else {q[j]=q[j-1];row[j-1]=0;}
        }
        p.swap(q);
    }
    Edit l(n,1),r(m,1);size_t i=n,j=m;
    while(i && j){
        auto w=d[(i-1)*m+j-1];
        if(w==2){l[--i]=0;r[--j]=0;}
        else if(w==1)i--;else j--;
    }
    return {move(l),move(r)};
}
template<class Op>void every(const vector<U>&t,Op fn){
   int n=t.size();
   auto at=[&](int i){return i<0?U(131):i>=n?U(977):t[i];};
   const U prime=0x9e3779b97f4a7c15ULL;
   for(int i=0;i<n;i++){
       U x=at(i),a=at(i-1),b=at(i+1),c=at(i+2),r=(i<14?1:i>=n-14?2:3+4*i/n);
       U keys[]={x,a*prime+x,x*prime+b,(a*prime+x)*prime+b,x*prime+c,x*prime+r};
       for(int f=0;f<NF;f++){
           U k=mix(keys[f]+(f+10)*0x5bd1e995ULL);
           fn(i,f,k?k:1);
       }
   }
}
void add(Counts&a,const vector<U>&v,int j,const Edit&e){
    every(v,[&](int i,int f,U h){a.add(h,j,j==1?0:e[i]);});
}
void features(const Counts& a,const Counts* sub,const vector<U>& v,float*x){
    int len=v.size(),counts[NB]={};
    for(int i=0;i<len;i++)counts[i*NB/len]++;
    every(v,[&](int i,int f,U key){
        int pos=i*NB/len;
        auto z=a.fetch(key);
        if(sub){auto u=sub->fetch(key);for(int j=0;j<5;j++)z[j]-=u[j];}
        double h=z[0],g=z[1],r=z[2],lost=z[3],added=z[4],sum=h+g+r;
        auto q=x+(pos*NF+f)*W;
        q[0]+=log1p(sum);q[1]+=h==0;q[2]+=r==0;q[3]+=g==0;
        q[4]+=(lost+added)/(h+r+1.);
        q[5]+=log((h+1)/(r+1));q[6]+=log((g+1)/(.5*(h+r)+1));
        q[7]+=log((lost+1)/(added+1));
        q[8]+=log((h-lost+1)/(r-added+1));
        q[9]+=(lost+.5)/(h+1)-(added+.5)/(r+1);
        double delta=asinh((lost-added)/sqrt(lost+added+3));
        q[10]+=delta;q[11]+=fabs(delta);
        q[12]+=asinh((2*g-h-r)/sqrt(3+4*g+h+r));
        q[13]=max(double(q[13]),delta);q[14]=max(double(q[14]),-delta);
    });
    for(int r=0;r<NB;r++)for(int f=0;f<NF;f++)
      for(int j=0;j<W-2;j++)x[(r*NF+f)*W+j]/=max(counts[r],1);
}
int main(int argc,char**argv){
#ifdef _WIN32
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
 if(argc!=3)return 2;
 ios::sync_with_stdio(false);cin.tie(nullptr);
 int train=atoi(argv[1]),power=atoi(argv[2]);
 vector<string> docs;uint32_t len;
 while(cin.read((char*)&len,4)){
   if(len>8000000)return 3;string s(len,' ');if(!cin.read(s.data(),len))return 4;docs.push_back(move(s));
 }
 if(train%3||train<3||train>(int)docs.size())return 5;
 vector<Edit> ed(train);int ng=train/3;
 #pragma omp parallel for schedule(dynamic,4)
 for(int g=0;g<ng;g++){
    int i=g*3;auto p=flags(tokens(docs[i],true),tokens(docs[i+2],true));
    ed[i]=move(p.first);ed[i+2]=move(p.second);
 }
 Counts a(power);
 for(int i=0;i<train;i++){
    add(a,tokens(docs[i],true),i%3,ed[i]);
    if(a.used*100>a.mask*83){cerr<<"increase power"<<endl;return 7;}
 }
 cerr<<"aligned groups="<<ng<<" keys="<<a.used<<endl;
 vector<array<float,NFEAT>> out(docs.size());
 #pragma omp parallel for schedule(dynamic,8)
 for(int g=0;g<ng+(int)docs.size()-train;g++){
   if(g<ng){
     vector<U> v[3];size_t limit=128;
     for(int j=0;j<3;j++){v[j]=tokens(docs[3*g+j],true);limit+=v[j].size()*NF;}
     int pow=8;while((1ULL<<pow)<2*limit)pow++;
     Counts sub(pow);for(int j=0;j<3;j++)add(sub,v[j],j,ed[3*g+j]);
     for(int j=0;j<3;j++)features(a,&sub,v[j],out[3*g+j].data());
   }else{
     int i=train+g-ng;auto v=tokens(docs[i],true);features(a,nullptr,v,out[i].data());
   }
 }
 cout.write((char*)out.data(),out.size()*sizeof(out[0]));return 0;
}
