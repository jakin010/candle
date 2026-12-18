#![cfg(feature = "metal")]

use candle_core::Device;

#[test]
fn opening_a_metal_ordinal_past_the_last_device_is_an_error() {
    let count = candle_metal_kernels::metal::Device::all().len();
    for ordinal in [count, count + 1, usize::MAX] {
        let err = Device::new_metal(ordinal).err();
        assert!(err.is_some(), "ordinal {ordinal} of {count} opened");
        let message = err.unwrap().to_string();
        assert!(
            message.contains(&format!("metal device {ordinal} does not exist")),
            "{message}"
        );
    }
    if count > 0 {
        assert!(Device::new_metal(count - 1).is_ok());
    }
}
