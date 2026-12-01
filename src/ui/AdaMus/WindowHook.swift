// What a window of the app does as it is shown, which SwiftUI does not say of its windows: told
// by a view in it (``WindowHook``), the window it is in. The library's window comes to the space
// shown (``WindowHook/toTheActiveSpace``); told so, as the tests of the window tell it, each
// window opens on the display with the menu bar (``WindowHook/toTheMainDisplay``).
import AppKit
import SwiftUI

/// Does ``found`` with the window this view is in, as it comes into one.
struct WindowHook: NSViewRepresentable {
    let found: (NSWindow) -> Void

    func makeNSView(context: Context) -> NSView { WindowWatch(found: found) }
    func updateNSView(_ view: NSView, context: Context) {}

    private final class WindowWatch: NSView {
        let found: (NSWindow) -> Void

        init(found: @escaping (NSWindow) -> Void) {
            self.found = found
            super.init(frame: .zero)
        }

        @available(*, unavailable)
        required init?(coder: NSCoder) { nil }

        override func viewDidMoveToWindow() {
            super.viewDidMoveToWindow()
            if let window { found(window) }
        }
    }
}

extension WindowHook {
    /// The window comes to the space shown, whenever it is shown again, instead of taking the
    /// operator to the space it was left on: over the main window in full screen too.
    static let toTheActiveSpace = WindowHook { $0.collectionBehavior.insert(.moveToActiveSpace) }

    /// Given as `-OnTheMainDisplay YES` to the app.
    static let mainDisplayArgument = "OnTheMainDisplay"

    /// Told so (``mainDisplayArgument``), the window opens on the display with the menu bar, not
    /// the one the operator works on, as macOS would place it: XCTest reaches that one wherever
    /// the operator works, and not one the screen is extended to, such as a television (2026-12-01).
    static let toTheMainDisplay = WindowHook { window in
        guard UserDefaults.standard.bool(forKey: mainDisplayArgument), let display = NSScreen.screens.first
        else { return }
        DispatchQueue.main.async {  // once SwiftUI has placed it
            window.setFrame(centred(window.frame.size, in: display.visibleFrame), display: true)
            window.makeKeyAndOrderFront(nil)  // shown there, not left on the space it opened on
            NSApp.activate()
        }
    }

    /// A window of ``size`` in the middle of ``area``, no larger than it.
    private static func centred(_ size: CGSize, in area: CGRect) -> CGRect {
        let fitting = CGSize(width: min(size.width, area.width), height: min(size.height, area.height))
        return CGRect(
            x: area.midX - fitting.width / 2, y: area.midY - fitting.height / 2, width: fitting.width,
            height: fitting.height)
    }
}
