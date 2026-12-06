#include "firstcut.h"
#include <cassert>

int main() {
    const std::vector<double> prefix{0,16,39,45,82,100};
    // At estimated 59 and 65 frames choose the sentence break over a clause.
    assert(p11::first_cut(0,5,{0,3,4,4,4},prefix,20)==3);
    // Skip phonetic/word markers, and ignore any punctuation past the cap.
    assert(p11::first_cut(0,5,{1,1,2,4,0},prefix,20)==0);
    // Pick the only eligible clause; cannot take hi itself.
    assert(p11::first_cut(0,5,{3,0,0,0,4},prefix,20)==1);
    // A 1-phoneme scope cannot be divided by the first-segment heuristic.
    assert(p11::first_cut(2,3,{4,4,4},std::vector<double>{0,42},20)==0);
}
