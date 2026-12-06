// What the sheet of a part marked and the comments in the inspector share: where a comment or a
// reply is written, a text view (HIG "Text fields": a text view for more than a little text),
// where Return begins a new line; and the button that copies where the data of a part lies, as
// the program writes it then, into the clipboard of the computer, and says so.
import AppKit
import SwiftUI

/// Where a comment or a reply is written: at least as high as a few lines, then higher with
/// what is written, up to a limit, past which it scrolls; until something is written, it says
/// what to write.
struct CommentEditor: View {
    let title: String
    let prompt: String
    @Binding var text: String

    /// The height of a line of the text, as the text view lays it out.
    static let line = NSLayoutManager().defaultLineHeight(for: .preferredFont(forTextStyle: .body))
    /// How far the text view begins a line from its edge, where the prompt stands too.
    static let inset = NSTextContainer().lineFragmentPadding

    var body: some View {
        TextEditor(text: $text)
            .font(.body)
            .scrollContentBackground(.hidden)
            .frame(
                minHeight: Self.line * CGFloat(Metrics.commentLines.lowerBound),
                maxHeight: Self.line * CGFloat(Metrics.commentLines.upperBound)
            )
            .fixedSize(horizontal: false, vertical: true)
            .overlay(alignment: .topLeading) {
                if text.isEmpty {
                    Text(prompt)
                        .foregroundStyle(.placeholder)
                        .padding(.leading, Self.inset)
                        .allowsHitTesting(false)
                        .accessibilityHidden(true)
                }
            }
            .accessibilityLabel(title)
    }
}

/// Copies what ``read`` gives into the clipboard of the computer, and then says it is copied;
/// what could not be read is said by ``problem``.
struct CopyButton: View {
    let read: () async throws -> String
    @Binding var problem: String?
    @State private var isCopied = false

    var body: some View {
        Button(isCopied ? "Copied" : "Copy", systemImage: isCopied ? "checkmark" : "doc.on.doc") {
            problem = nil
            isCopied = false
            Task {
                do {
                    let written = try await read()
                    NSPasteboard.general.clearContents()
                    NSPasteboard.general.setString(written, forType: .string)
                    isCopied = true
                } catch {
                    problem = error.localizedDescription
                }
            }
        }
    }
}
