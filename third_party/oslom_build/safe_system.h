// Forced-included when compiling OSLOM (third_party/oslom_build/build.sh). OSLOM calls system() with Unix shell
// commands; on Windows they would reach cmd.exe. Only the three commands OSLOM uses without external programs are
// carried out here, with std::filesystem, and only on paths ending in "_oslo_files" or inside the working folder.
#pragma once
#include <cstdlib>
#include <cstdio>
#include <filesystem>
#include <sstream>
#include <string>
inline int oslom_safe_system(const char* cmd) {
    namespace fs = std::filesystem; std::istringstream in(cmd); std::string op, a, b; in >> op;
    std::error_code ec; fs::path cwd = fs::current_path();
    auto inside = [&](const fs::path& p) { auto r = fs::weakly_canonical(fs::absolute(p), ec).lexically_relative(cwd).generic_string(); return !r.empty() && r.rfind("..", 0) != 0; };
    if (op == "mkdir") { in >> a; if (!inside(a)) return 1; fs::create_directories(a, ec); return ec ? 1 : 0; }
    if (op == "rm") { in >> a >> b; if (a != "-r" || b.size() < 13 || b.substr(b.size() - 13) != "_oslo_files/*") return 1;
        fs::path d = b.substr(0, b.size() - 2); if (!inside(d)) return 1; for (auto& e : fs::directory_iterator(d, ec)) fs::remove_all(e.path(), ec); return 0; }
    if (op == "cp") { in >> a >> b; if (!inside(a) || !inside(b)) return 1; fs::copy_file(a, b, fs::copy_options::overwrite_existing, ec); return ec ? 1 : 0; }
    std::fprintf(stderr, "[safe_system] refused: %s\n", cmd); return 1;
}
#define system oslom_safe_system
