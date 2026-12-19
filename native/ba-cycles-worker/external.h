#pragma once
#include <memory>
#include <string>
namespace ccl
{
class Session;
class Mesh;
} // namespace ccl
namespace ba
{
// One packed mesh export, borrowed through the last render callback.
class ExternalLease
{
  struct Impl;
  std::unique_ptr<Impl> impl;

public:
  ExternalLease();
  ~ExternalLease();
  void attach(ccl::Session &, ccl::Mesh *, const std::string &);
  static void verify_upload();
  std::string stats() const;
};
} // namespace ba
