#include "probe.hpp"

#include <filesystem>

#include "exl3/pack.hpp"

namespace gufo::ext::nemochonk_exl3 {

bool ProbeNemoChonkExl3(std::string_view model_root) {
  if (model_root.empty())
    return false;
  return IsNemoChonkExl3Pack(std::filesystem::path(model_root));
}

}  // namespace gufo::ext::nemochonk_exl3
