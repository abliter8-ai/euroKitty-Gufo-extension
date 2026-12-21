#ifndef NEMOCHONK_EXL3_PROBE_HPP_
#define NEMOCHONK_EXL3_PROBE_HPP_

#include <string_view>

namespace gufo::ext::nemochonk_exl3 {

/// GPU-free directory probe for NemoChonk EXL3 mul1 safetensors checkpoints.
[[nodiscard]] bool ProbeNemoChonkExl3(std::string_view model_root);

}  // namespace gufo::ext::nemochonk_exl3

#endif  // NEMOCHONK_EXL3_PROBE_HPP_
