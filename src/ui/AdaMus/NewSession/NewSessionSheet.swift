// A new session, in a sheet over the window (HIG "Sheets"): the form, in the order the session
// needs it (the source with its recording, the audio output, the source of its music, the name),
// then the session as it runs, with a button that stops it. The music source, a song, is chosen
// in the window of the song library, which Choose… opens beside the sheet (HIG "Sheets": other
// windows of the app can be used while one is open). Start takes seconds (the song is readied, the
// headset opened): the form stays meanwhile, its button saying so, and the session is shown to run
// once its music plays. Once it has ended and been analysed, the sheet closes on its overview.
import SwiftUI

struct NewSessionSheet: View {
    let ended: (String) -> Void
    /// A run that did not end well may still have left a session to list.
    let failed: () -> Void
    @Environment(\.dismiss) private var dismiss
    @State private var model: NewSessionModel
    @State private var run: RunModel?
    @Environment(\.openWindow) private var openWindow

    init(
        api: APIClient, library: LibraryModel, ended: @escaping (String) -> Void, failed: @escaping () -> Void
    ) {
        self.ended = ended
        self.failed = failed
        _model = State(initialValue: NewSessionModel(api: api, library: library))
    }

    var body: some View {
        ZStack {  // one view whatever it shows, so that its tasks go on as the session begins to run
            if let run, run.played {
                RunningView(run: run, name: model.name)
            } else {
                SessionFormView(model: model, run: run) {
                    model.askLibraryForSong()
                    openWindow(id: LibraryWindow.id)
                } started: { started in
                    run = RunModel(api: model.api, state: started)
                }
            }
        }
        .frame(width: Metrics.sheetWidth)
        .interactiveDismissDisabled(run != nil)
        .task { await model.open() }
        .task(id: run?.run) {
            guard let run else { return }
            await run.follow()
            if !Task.isCancelled { finish(run) }  // not when the window has gone
        }
        .onDisappear { model.library.choose = nil }  // the library chooses for this form no more
        .alert(
            model.runEnded ? "The Session Did Not Finish" : "The Session Could Not Start",
            isPresented: Binding(get: { model.problem != nil }, set: { if !$0 { model.dismissProblem() } })
        ) {
            Button("OK") {}
        } message: {
            Text(model.problem ?? "")
        }
    }

    private func finish(_ run: RunModel) {
        switch run.outcome {
        case .stored(let id):
            ended(id)
            dismiss()
        case .failed(let why):
            self.run = nil  // back to the form, which says what went wrong
            model.reportRun(problem: why, started: run.played)
            failed()
        case .cancelled:
            dismiss()
        }
    }
}

struct SessionFormView: View {
    @Bindable var model: NewSessionModel
    /// The session asked for, while it starts.
    let run: RunModel?
    /// Opens the song library, where the music source is chosen.
    let chooseSong: () -> Void
    let started: (RunState) -> Void

    private var starting: Bool { model.starting || run != nil }

    var body: some View {
        Form {
            Section {
                sourcePicker
                if let recordings = model.source?.recordings, !recordings.isEmpty {
                    Picker(
                        "Recording", selection: Binding(get: { model.recording }, set: { model.chosenRecording = $0 })
                    ) {
                        ForEach(recordings, id: \.self) { Text($0).tag(Optional($0)) }
                    }
                    .accessibilityLabel("Recording")  // as the name below
                }
                outputPicker
                musicSourcePicker
                TextField("Name", text: $model.name, prompt: Text("Required"))
                    .accessibilityLabel("Name")  // the form shows its title beside it, unread
                if let hint = model.nameProblem {
                    Text(hint).font(.callout).foregroundStyle(.red)
                }
            } footer: {
                VStack(alignment: .leading, spacing: Metrics.Spacing.tight) {
                    if let warning = model.check?.warning {
                        Label(warning, systemImage: "exclamationmark.triangle").foregroundStyle(.secondary)
                    }
                    if let problem = model.check?.problem {
                        Label(problem, systemImage: "xmark.octagon").foregroundStyle(.red)
                    }
                }
                .font(.callout)
            }
        }
        .formStyle(.grouped)
        .disabled(starting)  // what is starting is what was chosen
        .navigationTitle("New Session")
        // what the program says of the choice; a later choice cancels the look at an earlier one
        .task(id: [model.source?.id, model.recording]) { await model.checkChoice() }
        .toolbar {
            ToolbarItem(placement: .cancellationAction) {
                Button("Cancel", role: .cancel) {
                    if let run { Task { await run.stop() } } else { dismiss() }
                }
                .disabled(model.starting || run?.stopping == true)
            }
            ToolbarItem(placement: .confirmationAction) {
                Button {
                    Task { if let state = await model.start() { started(state) } }
                } label: {
                    if starting {  // HIG "Buttons": a button whose action takes a while says so itself
                        HStack(spacing: Metrics.Spacing.symbol) {
                            ProgressView().controlSize(.small).accessibilityHidden(true)  // its text says it
                            Text("Starting…")
                        }
                    } else {
                        Text("Start")
                    }
                }
                .disabled(starting || !model.canStart)
            }
        }
    }

    @Environment(\.dismiss) private var dismiss

    @ViewBuilder private var sourcePicker: some View {
        if let form = model.form, form.sources.isEmpty {
            LabeledContent("Source") {
                Text(model.lookingForHeadset ? "Looking for the headset…" : form.sourcesHint)
                    .foregroundStyle(.secondary)
            }
        } else {
            LabeledContent("Source") {
                HStack {
                    Picker("Source", selection: Binding(get: { model.source?.id }, set: { model.chosenSource = $0 })) {
                        ForEach(model.form?.sources ?? []) { Text($0.title).tag(Optional($0.id)) }
                    }
                    .labelsHidden()
                    lookAgain
                }
            }
        }
    }

    /// The song the music is made of, and the button that opens the song library, where it is
    /// chosen. A long title is cut short at its end: it never pushes the row onto two lines.
    private var musicSourcePicker: some View {
        LabeledContent("Music Source") {
            HStack {
                if let song = model.song {
                    let called = "\(song.title) – \(song.artist ?? unknownArtist)"
                    Text(called)
                        .lineLimit(1)
                        .frame(maxWidth: Metrics.songInForm, alignment: .trailing)
                        .help(called)
                }
                Button("Choose…", action: chooseSong)
            }
        }
    }

    @ViewBuilder private var outputPicker: some View {
        LabeledContent("Audio Output") {
            HStack {
                if let outputs = model.outputs, outputs.outputs.isEmpty {
                    Text(outputs.hint).foregroundStyle(.secondary)
                } else {
                    Picker(
                        "Audio Output", selection: Binding(get: { model.output?.id }, set: { model.chosenOutput = $0 })
                    ) {
                        ForEach(model.outputs?.outputs ?? []) { Text($0.title).tag(Optional($0.id)) }
                    }
                    .labelsHidden()
                }
                lookForOutputs
            }
        }
    }

    /// The button that looks for the audio outputs again; while they are read, a spinner in its
    /// place.
    @ViewBuilder private var lookForOutputs: some View {
        if model.lookingForOutputs {
            ProgressView()
                .controlSize(.small)
                .help("Looking for audio outputs")
        } else {
            Button("Look for Audio Outputs Again", systemImage: "arrow.clockwise") {
                Task { await model.lookForOutputs() }
            }
            .labelStyle(.iconOnly)
            .help("Look for audio outputs again")
        }
    }

    /// The button that looks for the headset again; while it looks, a spinner in its place
    /// (HIG "Progress indicators": by the control that began it, without a label).
    @ViewBuilder private var lookAgain: some View {
        if model.lookingForHeadset {
            ProgressView()
                .controlSize(.small)
                .help("Looking for the headset")
        } else {
            Button("Look for the Headset Again", systemImage: "arrow.clockwise") {
                Task { await model.lookForSources() }
            }
            .labelStyle(.iconOnly)
            .help("Look for the headset again")
        }
    }
}

/// The session as it runs: what it is doing, and the button that stops it.
struct RunningView: View {
    let run: RunModel
    let name: String

    /// Stop is no default button: a Return pressed by chance does not end a recording (HIG
    /// "Alerts": no default where people should not act without reading).
    var body: some View {
        VStack(spacing: Metrics.Spacing.regular) {
            ProgressView()
            Text(title).font(.title3.weight(.semibold))
            Text(name).foregroundStyle(.secondary)
            Button("Stop") { Task { await run.stop() } }
                .controlSize(.large)
                .disabled(run.stopping || run.state.phase == .finishing)
                .padding(.top, Metrics.Spacing.small)
            if let problem = run.problem {
                Text(problem).font(.callout).foregroundStyle(.secondary).multilineTextAlignment(.center)
            }
        }
        .padding(Metrics.Spacing.sheet)
        .frame(maxWidth: .infinity)
    }

    private var title: String {
        switch run.state.phase {
        case .starting, .running, .idle: run.stopping ? "Stopping the Session…" : "Session Is Running"
        case .finishing: "Analysing the Session…"
        }
    }
}
