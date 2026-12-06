// What a window of the app does as it is shown, which SwiftUI does not say of its windows: told
// by a view in it (``WindowHook``), the window it is in. The library's window comes to the space
// shown (``WindowHook/toTheActiveSpace``).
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
}
