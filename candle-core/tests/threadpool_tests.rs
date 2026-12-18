// The global pool can be built once per process, so this file holds one test.

use candle_core::utils::{get_num_threads, init_global_threadpool, num_threads_from_env};

#[test]
fn the_global_pool_and_get_num_threads_use_the_given_count() {
    let threads = num_threads_from_env() + 3;
    init_global_threadpool(threads);
    assert_eq!(rayon::current_num_threads(), threads);
    assert_eq!(get_num_threads(), threads);

    init_global_threadpool(1);
    assert_eq!(get_num_threads(), threads);
}
