#ifndef NEMOCHONK_EXL3_RUNNER_HPP_
#define NEMOCHONK_EXL3_RUNNER_HPP_

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::ext::nemochonk_exl3 {

[[nodiscard]] std::shared_ptr<TextModelRunner> CreateNemoChonkExl3Runner(
    const TextRunnerOptions& options, std::string* error);

}  // namespace gufo::ext::nemochonk_exl3

#endif  // NEMOCHONK_EXL3_RUNNER_HPP_
