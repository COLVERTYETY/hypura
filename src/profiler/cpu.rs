#[cfg(target_os = "macos")]
use std::ffi::CStr;

use crate::profiler::types::CpuProfile;

/// Cross-platform total logical core count.
pub fn total_logical_cores() -> u32 {
    #[cfg(target_os = "macos")]
    {
        return sysctl_u32("hw.ncpu").unwrap_or(1);
    }
    #[cfg(not(target_os = "macos"))]
    {
        std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1)
    }
}

/// Cross-platform machine model string.
pub fn machine_model() -> String {
    #[cfg(target_os = "macos")]
    {
        return sysctl_string("hw.model").unwrap_or_else(|_| "Unknown".into());
    }
    #[cfg(target_os = "linux")]
    {
        // /sys/class/dmi/id/product_name is the typical OEM-set name.
        if let Ok(s) = std::fs::read_to_string("/sys/class/dmi/id/product_name") {
            let t = s.trim();
            if !t.is_empty() {
                return t.to_string();
            }
        }
        "Unknown".into()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        "Unknown".into()
    }
}

#[cfg(target_os = "macos")]
pub fn profile_cpu() -> anyhow::Result<CpuProfile> {
    let model_name = sysctl_string("machdep.cpu.brand_string")
        .unwrap_or_else(|_| "Unknown".to_string());

    let total_cores = sysctl_u32("hw.ncpu").unwrap_or(1);
    let cores_performance = sysctl_u32("hw.perflevel0.physicalcpu").unwrap_or(total_cores);
    let cores_efficiency = sysctl_u32("hw.perflevel1.physicalcpu").unwrap_or(0);

    let is_apple_silicon = cfg!(target_arch = "aarch64") && model_name.contains("Apple");

    let int8_gflops = estimate_int8_gflops(&model_name);

    Ok(CpuProfile {
        model_name,
        cores_performance,
        cores_efficiency,
        has_amx: is_apple_silicon,
        has_neon: cfg!(target_arch = "aarch64"),
        has_avx512: false,
        has_avx2: false,
        int8_gflops,
    })
}

#[cfg(target_os = "linux")]
pub fn profile_cpu() -> anyhow::Result<CpuProfile> {
    // /proc/cpuinfo: parse "model name" (first occurrence) and aggregate
    // CPU flags. Linux exposes hybrid P/E core split via cpufreq's
    // "cpu_capacity" sysfs node; if absent (older kernels) fall back to
    // logical core count.
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").unwrap_or_default();

    let mut model_name = String::from("Unknown");
    let mut flags = String::new();
    for line in cpuinfo.lines() {
        if model_name == "Unknown" {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some(v) = rest.split(':').nth(1) {
                    model_name = v.trim().to_string();
                }
            }
        }
        if flags.is_empty() {
            if let Some(rest) = line.strip_prefix("flags") {
                if let Some(v) = rest.split(':').nth(1) {
                    flags = v.trim().to_string();
                }
            }
        }
        if model_name != "Unknown" && !flags.is_empty() {
            break;
        }
    }

    let total_logical = std::thread::available_parallelism()
        .map(|n| n.get() as u32)
        .unwrap_or(1);

    // Intel hybrid topology: count P-cores via /sys/devices/cpu_core (Hybrid
    // perf-mon driver) or fall back to half of logical (heuristic).
    let (cores_performance, cores_efficiency) = detect_hybrid_split(total_logical);

    let has_avx2 = flags.split_whitespace().any(|f| f == "avx2");
    let has_avx512 = flags.split_whitespace().any(|f| f.starts_with("avx512"));
    let has_neon = cfg!(target_arch = "aarch64");

    let int8_gflops = estimate_int8_gflops(&model_name);
    let has_amx = cfg!(target_arch = "aarch64") && model_name.contains("Apple");

    Ok(CpuProfile {
        model_name,
        cores_performance,
        cores_efficiency,
        has_amx,
        has_neon,
        has_avx512,
        has_avx2,
        int8_gflops,
    })
}

#[cfg(target_os = "linux")]
fn detect_hybrid_split(total_logical: u32) -> (u32, u32) {
    // Best-effort Intel hybrid P/E split via /sys/devices/cpu_core/cpus and
    // /sys/devices/cpu_atom/cpus. If neither file exists (homogeneous CPU,
    // older kernels), report all cores as performance cores.
    fn count_cpu_mask(path: &str) -> Option<u32> {
        let s = std::fs::read_to_string(path).ok()?;
        // Format: "0-5,16-21" — sum of inclusive ranges.
        let mut total = 0u32;
        for part in s.trim().split(',') {
            if let Some((lo, hi)) = part.split_once('-') {
                let lo: u32 = lo.trim().parse().ok()?;
                let hi: u32 = hi.trim().parse().ok()?;
                total += hi - lo + 1;
            } else if let Ok(n) = part.trim().parse::<u32>() {
                let _ = n;
                total += 1;
            }
        }
        Some(total)
    }

    let p = count_cpu_mask("/sys/devices/cpu_core/cpus").unwrap_or(0);
    let e = count_cpu_mask("/sys/devices/cpu_atom/cpus").unwrap_or(0);
    if p > 0 {
        (p, e)
    } else {
        (total_logical, 0)
    }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn profile_cpu() -> anyhow::Result<CpuProfile> {
    Ok(CpuProfile {
        model_name: "Unknown".to_string(),
        cores_performance: std::thread::available_parallelism()
            .map(|n| n.get() as u32)
            .unwrap_or(1),
        cores_efficiency: 0,
        has_amx: false,
        has_neon: cfg!(target_arch = "aarch64"),
        has_avx512: false,
        has_avx2: false,
        int8_gflops: 2.0,
    })
}

fn estimate_int8_gflops(model_name: &str) -> f64 {
    // Ordered specific-first so "M4 Max" matches before "M4"
    let specs: &[(&str, f64)] = &[
        ("M5 Ultra", 44.0),
        ("M5 Max", 22.0),
        ("M5 Pro", 11.0),
        ("M5", 5.5),
        ("M4 Ultra", 40.0),
        ("M4 Max", 20.0),
        ("M4 Pro", 10.0),
        ("M4", 5.0),
        ("M3 Ultra", 32.0),
        ("M3 Max", 16.0),
        ("M3 Pro", 8.0),
        ("M3", 4.0),
        ("M2 Ultra", 24.0),
        ("M2 Max", 12.0),
        ("M2 Pro", 6.0),
        ("M2", 3.0),
        ("M1 Ultra", 20.0),
        ("M1 Max", 10.0),
        ("M1 Pro", 4.0),
        ("M1", 2.0),
        // Intel Core Ultra (Meteor/Arrow/Lunar Lake) — rough P-core figures
        // for AVX2 + AVX-VNNI INT8 GEMM at all-core sustained boost.
        ("Core(TM) Ultra 9", 4.0),
        ("Core(TM) Ultra 7", 3.0),
        ("Core(TM) Ultra 5", 2.5),
        ("Core(TM) i9", 4.5),
        ("Core(TM) i7", 3.5),
        ("Core(TM) i5", 2.5),
    ];

    for (pattern, gflops) in specs {
        if model_name.contains(pattern) {
            return *gflops;
        }
    }

    tracing::warn!("Unknown CPU model '{model_name}', using conservative INT8 GFLOPS estimate");
    2.0
}

#[cfg(target_os = "macos")]
pub(crate) fn sysctl_string(name: &str) -> anyhow::Result<String> {
    let c_name = std::ffi::CString::new(name)?;
    let mut size: libc::size_t = 0;

    let ret = unsafe {
        libc::sysctlbyname(c_name.as_ptr(), std::ptr::null_mut(), &mut size, std::ptr::null_mut(), 0)
    };
    anyhow::ensure!(ret == 0, "sysctlbyname({name}) failed: {}", std::io::Error::last_os_error());

    let mut buf = vec![0u8; size];
    let ret = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            buf.as_mut_ptr() as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    anyhow::ensure!(ret == 0, "sysctlbyname({name}) read failed: {}", std::io::Error::last_os_error());

    let cstr = CStr::from_bytes_until_nul(&buf)
        .unwrap_or_else(|_| unsafe { CStr::from_ptr(buf.as_ptr() as *const i8) });
    Ok(cstr.to_string_lossy().to_string())
}

// Intel port (Phase 1 stub): sysctlbyname is macOS-only. Phase 4 replaces
// callers with /proc-backed equivalents. Until then we return Err so the
// fallback paths in profile_cpu() kick in.
#[cfg(not(target_os = "macos"))]
pub(crate) fn sysctl_string(name: &str) -> anyhow::Result<String> {
    anyhow::bail!("sysctl_string({name}) is not available on this platform")
}

#[cfg(target_os = "macos")]
pub(crate) fn sysctl_u32(name: &str) -> anyhow::Result<u32> {
    let c_name = std::ffi::CString::new(name)?;
    let mut value: u32 = 0;
    let mut size = std::mem::size_of::<u32>() as libc::size_t;

    let ret = unsafe {
        libc::sysctlbyname(
            c_name.as_ptr(),
            &mut value as *mut u32 as *mut libc::c_void,
            &mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    anyhow::ensure!(ret == 0, "sysctlbyname({name}) failed: {}", std::io::Error::last_os_error());
    Ok(value)
}

#[cfg(not(target_os = "macos"))]
pub(crate) fn sysctl_u32(name: &str) -> anyhow::Result<u32> {
    anyhow::bail!("sysctl_u32({name}) is not available on this platform")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_cpu() {
        let cpu = profile_cpu().unwrap();
        assert!(!cpu.model_name.is_empty());
        assert!(cpu.cores_performance > 0);
        assert!(cpu.int8_gflops > 0.0);
        #[cfg(target_arch = "aarch64")]
        assert!(cpu.has_neon);
    }

    #[test]
    fn test_lookup_ordering() {
        assert_eq!(estimate_int8_gflops("Apple M2 Max"), 12.0);
        assert_eq!(estimate_int8_gflops("Apple M2 Pro"), 6.0);
        assert_eq!(estimate_int8_gflops("Apple M2"), 3.0);
        assert_eq!(estimate_int8_gflops("Apple M1 Max"), 10.0);
    }
}
