//! Progress on the Windows taskbar button (the green bar behind the icon).

use raw_window_handle::HasWindowHandle;

#[derive(Default)]
pub struct Taskbar {
    #[cfg(windows)]
    list: Option<windows::Win32::UI::Shell::ITaskbarList3>,
    #[cfg(windows)]
    tried: bool,
}

impl Taskbar {
    /// `percent`: Some(0..=100) shows the bar, None hides it.
    #[cfg(windows)]
    pub fn set(&mut self, window: &impl HasWindowHandle, percent: Option<u32>) {
        use raw_window_handle::RawWindowHandle;
        use windows::Win32::Foundation::HWND;
        use windows::Win32::System::Com::{CoCreateInstance, CoInitializeEx, CLSCTX_INPROC_SERVER, COINIT_APARTMENTTHREADED};
        use windows::Win32::UI::Shell::{ITaskbarList3, TaskbarList, TBPF_NOPROGRESS, TBPF_NORMAL};

        let Ok(handle) = window.window_handle() else { return };
        let RawWindowHandle::Win32(w) = handle.as_raw() else { return };
        let hwnd = HWND(w.hwnd.get() as *mut core::ffi::c_void);
        if !self.tried {
            self.tried = true;
            unsafe {
                // Usually already done by the window library; harmless if so.
                let _ = CoInitializeEx(None, COINIT_APARTMENTTHREADED);
                if let Ok(list) = CoCreateInstance::<_, ITaskbarList3>(&TaskbarList, None, CLSCTX_INPROC_SERVER) {
                    if list.HrInit().is_ok() {
                        self.list = Some(list);
                    }
                }
            }
        }
        let Some(list) = &self.list else { return };
        unsafe {
            match percent {
                Some(p) => {
                    let _ = list.SetProgressState(hwnd, TBPF_NORMAL);
                    let _ = list.SetProgressValue(hwnd, p.min(100) as u64, 100);
                }
                None => {
                    let _ = list.SetProgressState(hwnd, TBPF_NOPROGRESS);
                }
            }
        }
    }

    #[cfg(not(windows))]
    pub fn set(&mut self, _window: &impl HasWindowHandle, _percent: Option<u32>) {}
}
