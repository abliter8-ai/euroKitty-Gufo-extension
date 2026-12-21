#include <gufo/ext/registry.hpp>

#include "text/tool_dialect.hpp"

void nemochonk_exl3_register(gufo::ext::Registry&) {
  // Register the NemoChonk tool dialect unconditionally so both CPU-only and
  // HIP builds expose it cleanly.
  gufo::ext::RegisterToolDialect(
      gufo::ext::nemochonk_exl3::text::dialect::MakeToolDialect());
}
