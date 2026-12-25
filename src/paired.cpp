// Paired document frequencies. No probing of validation items during table construction.
#include <bits/stdc++.h>
#ifdef _WIN32
#include <io.h>
#include <fcntl.h>
#endif
using namespace std;
using U=uint64_t;
constexpr int D=96;
struct Entry {U key=0; uint16_t h[8]={};};
using Row=array<double,D>;
struct Table {
 vector<Entry> a; size_t mask,used=0;
 explicit Table(int p):a(size_t(1)<<p),mask(a.size()-1){}
 size_t pos(U x)const{
   size_t t=(x>>3)&mask;
   while(a[t].key && a[t].key!=x)t=(t+1)&mask;
   return t;
 }
 void put(U x,unsigned bit){
   auto &e=a[pos(x)];if(!e.key){e.key=x;used++;}
   if(used*100>mask*82)throw runtime_error("increase table power");
   e.h[bit]++;
 }
};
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
void grams(vector<U>& keys,const string&s,int bit,bool word,int n,int gap){
 auto z=tokens(s,word);
 for(int i=0;i+(n-1)*gap<(int)z.size();i++){
   U h=0;
   for(int j=0;j<n;j++)h=h*0x9e3779b97f4a7c15ULL+z[i+j*gap];
   h=mix(h)&~7ULL;
   keys.push_back((h?h:8)|bit);
 }
}
template<class F>void scan(const vector<string>& corpus,int start,int count,bool w,int n,int gap,F visit){
 vector<U> keys;
 for(int j=0;j<count;j++)grams(keys,corpus[start+j],1<<j,w,n,gap);
 sort(keys.begin(),keys.end());
 for(size_t s=0;s<keys.size();){
   U h=keys[s]&~7ULL;int mask=0;array<int,3> tf{};
   do{
    unsigned bit=keys[s]&7;
    mask|=bit;tf[__builtin_ctz(bit)]++;s++;
   }while(s<keys.size() && (keys[s]&~7ULL)==h);
   visit(h,mask,tf);
 }
}
// Seven presence patterns across a matched training triple. Drop its whole
// contribution before counting discordant pairs, including repeated tokens.
void score(Row& f,const int* h,int tf,int total){
 f[0]++;f[1]+=tf;
 if(total==0){f[2]++;f[3]+=tf;return;}
 int df[3]={h[1]+h[3]+h[5]+h[7],h[2]+h[3]+h[6]+h[7],h[4]+h[5]+h[6]+h[7]};
 int offset=6+24*(total<4?0:total<32?1:2);
 auto a=f.data()+offset;
 a[0]++; a[1]+=log1p(total);a[2]+=double(h[5])/total;a[3]+=double(h[7])/total;
 a[4]+=double(h[1]+h[2]+h[4])/total;
 a[5]+=double(h[3]+h[6])/total;
 f[4]+=(total==1);f[5]+=tf*log1p(total);
 for(int j=0;j<3;j++){
    int k=(j+1)%3;
    int both=h[(1<<j)|(1<<k)]+h[7], pa=df[j]-both,pb=df[k]-both;
    // Conditional sign and strength of within-source changes. Both-present cases
    // never increase the variance term.
    double z=(pa-pb)/sqrt(4.+pa+pb);
    auto b=a+6+6*j;
    b[0]+=z; b[1]+=max(z,0.);b[2]+=log((pa+1.5)/(pb+1.5));
    b[3]+=(df[j]==0);b[4]+=double(h[1<<j])/total;b[5]+=double(both)/total;
    auto c=f.data()+78+6*j;
    c[0]+=tf*z;c[1]+=tf*abs(z);
    c[2]+=(z>=2.);c[3]+=(z<=-2.);
    c[4]=max(c[4],z);c[5]=max(c[5],-z);
 }
}
int main(int argc,char**argv){
#ifdef _WIN32
 _setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);
#endif
 if(argc!=6)return 2;
 bool w=string(argv[1])=="w";int n=atoi(argv[2]),gap=atoi(argv[3]),train=atoi(argv[4]),power=atoi(argv[5]);
 ios::sync_with_stdio(false);cin.tie(nullptr);
 vector<string> d;uint32_t len;
 while(cin.read((char*)&len,4)){
    if(len>8000000)return 3;
    string s(len,' ');if(!cin.read(s.data(),len))return 4;d.push_back(move(s));
 }
 if(train%3||train<3||train>(int)d.size())return 5;
 Table tbl(power);
 for(int i=0;i<train;i+=3){
   scan(d,i,3,w,n,gap,[&](U h,int mask,auto tf){tbl.put(h,mask);});
 }
 cerr<<"paired keys="<<tbl.used<<" power="<<power<<" train="<<train<<endl;
 vector<array<float,D>> out(d.size());
 int ng=train/3;
 #pragma omp parallel for schedule(dynamic,8)
 for(int r=0;r<ng+(int)d.size()-train;r++){
    int i=r<ng?3*r:train+r-ng,count=r<ng?3:1;
    Row rows[3]={};
    scan(d,i,count,w,n,gap,[&](U key,int mask,auto tf){
      auto &e=tbl.a[tbl.pos(key)];int h[8]={},total=0;
      for(int j=1;j<8;j++){h[j]=int(e.h[j])-(i<train && j==mask);total+=h[j];}
      for(int j=0;j<count;j++)if(tf[j])score(rows[j],h,tf[j],total);
    });
    for(int j=0;j<count;j++){
       auto &x=rows[j];double den=max(1.,x[0]),num=max(1.,x[1]);
       for(int q=0;q<D;q++){
         double val=x[q]/den;
         if(q==0)val=x[0]/num;
         if(q==1)val=log1p(x[1]);
         if(q==3||q==5||(q>=78 && (q-78)%6<2))val=x[q]/num;
         if(q>=78&&(q-78)%6>=4)val=x[q];
         out[i+j][q]=float(val);
       }
    }
 }
 cout.write((char*)out.data(),out.size()*sizeof(out[0]));return 0;
}
