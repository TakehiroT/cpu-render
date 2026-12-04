// 決定論の検証では GCD と同じ仕事の分割を呼び出し元の1スレッドで実行する。
#pragma once
#ifdef __APPLE__
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>

inline void raster_apply(size_t count, void *context,
                         void (*work)(void *, size_t)) {
  static const bool serial = [] {
    const char *setting = std::getenv("CPU_RENDER_SERIAL");
    return setting && std::strcmp(setting, "1") == 0;
  }();
  if (serial) {
    for (size_t i = 0; i < count; ++i)
      work(context, i);
    return;
  }
  dispatch_apply_f(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                   context, work);
}
#endif
