#include <cstddef>
#include <cstdint>

#include "emissions.hpp"
#include "gaussians.hpp"
#include "hmm_passes_impl.hpp"
#include "mlpackrkt.h"

namespace mlpackrkt {

template progress fit_hmm<gaussian_emission<full>>(const mlpackrkt_hmm_options&,
                                                   const mlpackrkt_sequences&,
                                                   const int64_t*,
                                                   const mlpackrkt_hmm&);
template void predict_hmm<gaussian_emission<full>>(const mlpackrkt_hmm&,
                                                   const mlpackrkt_sequences&,
                                                   const answers&);
template void sample_hmm<gaussian_emission<full>>(const mlpackrkt_hmm&, size_t,
                                                  double*, int64_t*, int64_t*);

template progress fit_hmm<gaussian_emission<diagonal>>(
    const mlpackrkt_hmm_options&, const mlpackrkt_sequences&, const int64_t*,
    const mlpackrkt_hmm&);
template void predict_hmm<gaussian_emission<diagonal>>(
    const mlpackrkt_hmm&, const mlpackrkt_sequences&, const answers&);
template void sample_hmm<gaussian_emission<diagonal>>(const mlpackrkt_hmm&,
                                                      size_t, double*, int64_t*,
                                                      int64_t*);

template progress fit_hmm<categorical_emission>(const mlpackrkt_hmm_options&,
                                                const mlpackrkt_sequences&,
                                                const int64_t*,
                                                const mlpackrkt_hmm&);
template void predict_hmm<categorical_emission>(const mlpackrkt_hmm&,
                                                const mlpackrkt_sequences&,
                                                const answers&);
template void sample_hmm<categorical_emission>(const mlpackrkt_hmm&, size_t,
                                               double*, int64_t*, int64_t*);

}  // namespace mlpackrkt
