#include <cstdint>
#include <iostream>
#include <optional>
#include <string_view>

int main() {
    constexpr std::string_view kProject = "cxl-kv-cache-sim";
    constexpr std::optional<std::uint64_t> kBlockTokens = 16;
    if (!kBlockTokens.has_value() || *kBlockTokens != 16) {
        return 1;
    }
    std::cout << kProject << ": C++17 toolchain smoke test passed (block_tokens="
              << *kBlockTokens << ")\n";
    return 0;
}
