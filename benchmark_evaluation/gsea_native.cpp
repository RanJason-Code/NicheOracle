#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>
struct Background { int n, permutations; std::vector<int> sizes; std::vector<std::vector<uint16_t>> hits; };
extern "C" void* make_background(int n, const int* sizes, int ns, int permutations, unsigned seed) {
 auto* b=new Background; b->n=n; b->permutations=permutations; b->sizes.assign(sizes,sizes+ns);
 b->hits.resize(ns); for(int s=0;s<ns;s++) b->hits[s].resize(size_t(permutations)*sizes[s]);
 std::mt19937 rng(seed); std::vector<uint16_t> order(n); std::iota(order.begin(),order.end(),0);
 for(int p=0;p<permutations;p++) { std::shuffle(order.begin(),order.end(),rng);
  for(int s=0;s<ns;s++) {auto start=b->hits[s].begin()+size_t(p)*sizes[s]; std::copy(order.begin(),order.begin()+sizes[s],start); std::sort(start,start+sizes[s]);}
 } return b;
}
extern "C" void free_background(void* ptr) {delete static_cast<Background*>(ptr);}
extern "C" void copy_background(void* ptr,int s,uint16_t* out) {auto& b=*static_cast<Background*>(ptr);std::copy(b.hits[s].begin(),b.hits[s].end(),out);}
static double enrichment(const double* weights, const uint16_t* hits, int k, int n) {
 double total=0; for(int j=0;j<k;j++) total+=weights[hits[j]];
 if(total<=0) return NAN;
 const double inv=1./total, miss=1./(n-k); double cum=0,hi=0,lo=0;
 for(int j=0;j<k;j++) {const double dec=(hits[j]-j)*miss; lo=std::min(lo,cum*inv-dec); cum+=weights[hits[j]]; hi=std::max(hi,cum*inv-dec);}
 return hi>-lo ? hi:lo;
}
extern "C" void score_gsea(void* ptr,const double* weights,const int* rank,const int* members,const int* offsets,int pathways,double* es,double* nes,double* posmean,double* negmean) {
 auto& b=*static_cast<Background*>(ptr); std::vector<int> lookup(b.n,-1);
 for(size_t s=0;s<b.sizes.size();s++) {int k=b.sizes[s]; lookup[k]=s; double positive=0,negative=0; int np=0,nn=0;
  for(int p=0;p<b.permutations;p++) {double v=enrichment(weights,b.hits[s].data()+size_t(p)*k,k,b.n); if(v>=0){positive+=v;np++;} else if(v<0){negative-=v;nn++;}}
  posmean[s]=np?positive/np:NAN; negmean[s]=nn?negative/nn:NAN;
 }
 std::vector<uint16_t> h;
 for(int p=0;p<pathways;p++) {int k=offsets[p+1]-offsets[p];h.resize(k);for(int j=0;j<k;j++)h[j]=rank[members[offsets[p]+j]];std::sort(h.begin(),h.end());
  es[p]=enrichment(weights,h.data(),k,b.n); int s=lookup[k]; nes[p]=es[p]/(es[p]>=0?posmean[s]:negmean[s]);
 }
}
