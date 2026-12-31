//! Test-hooks cloud mock environment seam (RT_CLOUD_MOCK_ENV = 49).

use crate::{set_err, set_out};

pub(crate) fn cloud_mock_env_op(payload: &[u8]) -> i32 {
    if !payload.is_empty() {
        set_err("cloud mock env expects an empty payload");
        return -1;
    }
    #[cfg(feature = "test-hooks")]
    {
        if let Some(raw) = std::env::var_os("BAKU_FARM_MOCK_HTTP") {
            let value = raw.to_string_lossy().into_owned();
            let name = "BAKU_FARM_MOCK_HTTP";
            match crate::encode_bsl([name, value.as_str()]) {
                Ok(buf) => crate::set_out_vec(buf),
                Err(message) => {
                    set_err(message);
                    return -1;
                }
            }
        } else {
            set_out(b"");
        }
    }
    #[cfg(not(feature = "test-hooks"))]
    {
        set_out(b"");
    }
    0
}
