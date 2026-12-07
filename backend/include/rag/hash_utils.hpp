#pragma once

#include <openssl/evp.h>

#include <iomanip>
#include <sstream>
#include <string>

namespace rag {

inline std::string sha256_hex(const std::string& input) {
    unsigned char hash[EVP_MAX_MD_SIZE];
    unsigned int len = 0;
    EVP_MD_CTX* ctx = EVP_MD_CTX_new();
    if (!ctx) return "";
    if (EVP_DigestInit_ex(ctx, EVP_sha256(), nullptr) == 1 &&
        EVP_DigestUpdate(ctx, input.data(), input.size()) == 1 &&
        EVP_DigestFinal_ex(ctx, hash, &len) == 1) {
        EVP_MD_CTX_free(ctx);
        std::ostringstream oss;
        oss << std::hex << std::setfill('0');
        for (unsigned int i = 0; i < len; ++i) {
            oss << std::setw(2) << static_cast<unsigned int>(hash[i]);
        }
        return oss.str();
    }
    EVP_MD_CTX_free(ctx);
    return "";
}

} // namespace rag
