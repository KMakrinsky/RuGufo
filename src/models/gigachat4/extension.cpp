#include <gufo/ext/registry.hpp>

#include "giga_tools.hpp"
void gigachat4_register(gufo::ext::Registry&) {
  gufo::ext::RegisterToolDialect(gufo::models::gigachat4::GigaToolDialect());
}
