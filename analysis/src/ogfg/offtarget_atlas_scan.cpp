// Exhaustive <=4 Hamming scan by five disjoint exact 4-base blocks.
// Every qualifying 20-mer has at least one exact block (pigeonhole principle).
#include <cstdint>
#include <vector>
#include <array>
#include <fstream>
#include <sstream>
#include <omp.h>
struct Candidate { uint64_t word; uint32_t pos; uint8_t pam, strand, promoter; };
extern "C" int atlas_scan(const uint8_t* seq, uint32_t length, uint32_t nstarts,
 const uint8_t* promoter, const uint64_t* queries, uint32_t nq, uint32_t nreal,
 uint64_t* counts, const char* hitpath, int threads) {
 std::vector<Candidate> sites;
 constexpr uint64_t mask=(1ULL<<40)-1, low=0x5555555555ULL;
 uint64_t forward=0, reverse=0; int valid=0;
 // Rolling 23 bases; only unambiguous full spacer + PAM windows enter the search.
 for(uint32_t j=0;j<length;++j) {
  uint8_t base=seq[j];
  if(base>3) {valid=0; forward=reverse=0; continue;}
  ++valid; forward=((forward<<2)|base)&((1ULL<<46)-1);
  // reverse-complement code, T C A G -> A G T C = xor 2.
  reverse=(reverse>>2)|(uint64_t(base^2)<<44);
  if(valid<23 || j<22) continue;
  uint32_t p=j-22; if(p>=nstarts) break;
  if(seq[p+22]==3 && (seq[p+21]==3 || seq[p+21]==2))
   sites.push_back({(forward>>6)&mask,p,uint8_t(seq[p+21]==3?0:1),0,promoter[p+9]});
  if(seq[p]==1 && (seq[p+1]==1 || seq[p+1]==0))
   sites.push_back({(reverse>>6)&mask,p,uint8_t(seq[p+1]==1?0:1),1,promoter[p+12]});
 }
 std::array<std::array<uint32_t,257>,5> offsets{};
 std::array<std::vector<uint32_t>,5> index;
 for(int b=0;b<5;++b) {
  auto &off=offsets[b];
  for(const auto &s:sites) ++off[((s.word>>(8*b))&255)+1];
  for(int k=1;k<=256;++k) off[k]+=off[k-1];
  auto cursor=off; index[b].resize(sites.size());
  for(uint32_t i=0;i<sites.size();++i) index[b][cursor[(sites[i].word>>(8*b))&255]++]=i;
 }
 std::ofstream output(hitpath);
 if(!output) return -1;
 #pragma omp parallel for schedule(dynamic,8) num_threads(threads)
 for(uint32_t q=0;q<nq;++q) {
  uint64_t query=queries[q]; std::ostringstream lines;
  for(int b=0;b<5;++b) {
   int key=(query>>(8*b))&255; auto &off=offsets[b];
   for(uint32_t k=off[key];k<off[key+1];++k) {
    const auto &s=sites[index[b][k]]; uint64_t diff=query^s.word;
    bool duplicate=false;
    for(int a=0;a<b;++a) if(((diff>>(8*a))&255)==0) {duplicate=true;break;}
    if(duplicate) continue;
    int mm=__builtin_popcountll((diff|(diff>>1))&low);
    if(mm>4) continue;
    // count axis: query, PAM (NGG/NAG), exact mismatches 0..4, scope (genome/promoter union).
    uint64_t* c=counts+((q*2+s.pam)*5+mm)*2;
    ++c[0]; c[1]+=s.promoter;
    // Real sites everywhere; null promoter sites for the full negative-control pipeline.
    if(q<nreal || s.promoter)
     lines<<q<<'\t'<<s.pos<<'\t'<<s.word<<'\t'<<int(s.pam)<<'\t'<<int(s.strand)<<'\t'<<mm<<'\t'<<int(s.promoter)<<'\n';
   }
  }
  std::string text=lines.str();
  #pragma omp critical
  output<<text;
 }
 return int(sites.size());
}
