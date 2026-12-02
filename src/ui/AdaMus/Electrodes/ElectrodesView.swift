// The electrodes of a session on the head, in two places. On the overview, a box: the head, which
// a drag turns; beside it, until one is chosen, what to do, then the name of the chosen electrode,
// what it records (scrolling when it is long) and a line from the name to its dot. On the
// timeline, the name of an electrode's track opens a popover: the same head, still, turned to
// that electrode, its name and what it records under it (HIG "Popovers"). Both draw the head the
// same way (HeadView); what is not in one of them is not made there at all.
import Metal
import RealityKit
import SwiftUI
import simd

/// The head drawn by RealityKit, only when it changes: made once and painted for the appearance;
/// drawn anew as SwiftUI updates it or its size changes; where it moves, advanced and drawn a
/// frame at a time, for as long as ``frame`` says it moves, then left still.
struct HeadView: NSViewRepresentable {
    let set: ElectrodeSet
    let dotRadius: Float
    /// What the head shows once it is made.
    let made: (HeadScene) -> Void
    /// What a frame of so many seconds does to it, and whether it moves on; nil where it stays still.
    var frame: ((HeadScene, Float) -> Bool)?
    /// Not read here: given, it makes SwiftUI update the view whenever the head is turned, chosen
    /// on or pointed at.
    var look: HeadTurner.Look?
    @Environment(\.colorScheme) private var scheme

    func makeNSView(context: Context) -> HeadCanvas {
        HeadCanvas(set: set, dotRadius: dotRadius, made: made)
    }

    func updateNSView(_ canvas: HeadCanvas, context: Context) {
        canvas.advance = frame
        canvas.paint(for: scheme)
        canvas.wake()
    }
}

/// Where the head is drawn: a Metal layer RealityKit renders the scene into, when asked. Without
/// either, it stays empty.
final class HeadCanvas: NSView {
    var advance: ((HeadScene, Float) -> Bool)?
    private let drawn: (scene: HeadScene, renderer: RealityRenderer)?
    /// The layer of the view, which it is drawn into.
    private let metal = CAMetalLayer()
    private var painted: ColorScheme?
    /// Calls ``step`` once a frame of the display; paused while the head is still.
    private var frames: CADisplayLink?
    private var lastFrame: CFTimeInterval?

    init(set: ElectrodeSet, dotRadius: Float, made: (HeadScene) -> Void) {
        if let scene = try? HeadScene(set: set, dotRadius: dotRadius), let renderer = try? RealityRenderer() {
            renderer.entities.append(contentsOf: [scene.root, scene.camera])
            renderer.activeCamera = scene.camera
            renderer.cameraSettings.colorBackground = .color(.clear)
            made(scene)
            drawn = (scene, renderer)
        } else {
            drawn = nil
        }
        metal.device = MTLCreateSystemDefaultDevice()
        metal.pixelFormat = .bgra8Unorm_srgb
        metal.framebufferOnly = false  // RealityKit renders into it as into any texture
        metal.isOpaque = false
        super.init(frame: .zero)
        wantsLayer = true
    }

    @available(*, unavailable)
    required init?(coder: NSCoder) { nil }

    override func makeBackingLayer() -> CALayer { metal }

    override func layout() {
        super.layout()
        fit()
    }

    override func viewDidChangeBackingProperties() {
        super.viewDidChangeBackingProperties()
        fit()
    }

    /// Out of its window, it lets go of its display link, which holds it; back in one, it goes on
    /// as it was.
    override func viewDidMoveToWindow() {
        super.viewDidMoveToWindow()
        guard window != nil else {
            frames?.invalidate()
            frames = nil
            return
        }
        fit()
        wake()
    }

    func paint(for scheme: ColorScheme) {
        guard scheme != painted else { return }
        painted = scheme
        drawn?.scene.paint(for: scheme)
    }

    /// Draw it as it is now; where it moves, frame after frame until it is still.
    func wake() {
        guard advance != nil, window != nil else { return draw() }
        if frames == nil {
            frames = displayLink(target: self, selector: #selector(step))
            frames?.add(to: .main, forMode: .common)
        }
        frames?.isPaused = false
    }

    /// A frame: as long as the one before, but never longer than two, which a spring takes in a
    /// step; a frame missed, or the time the view was hidden, would throw it.
    @objc private func step(_ link: CADisplayLink) {
        let seconds = lastFrame.map { min(link.timestamp - $0, 2 * link.duration) } ?? link.duration
        lastFrame = link.timestamp
        let moves = if let drawn, let advance { advance(drawn.scene, Float(seconds)) } else { false }
        draw()
        if !moves {
            link.isPaused = true
            lastFrame = nil
        }
    }

    /// The drawing as large as the view, in the pixels of its display; drawn anew.
    private func fit() {
        let scale = window?.backingScaleFactor ?? 1
        metal.contentsScale = scale
        metal.drawableSize = CGSize(width: bounds.width * scale, height: bounds.height * scale)
        draw()
    }

    private func draw() {
        guard let drawn, metal.drawableSize.width > 0, metal.drawableSize.height > 0,
            let drawable = metal.nextDrawable(),
            let output = try? RealityRenderer.CameraOutput(.singleProjection(colorTexture: drawable.texture))
        else { return }
        nonisolated(unsafe) let shown = drawable
        try? drawn.renderer.updateAndRender(deltaTime: 0, cameraOutput: output, onComplete: { _ in shown.present() })
    }
}

// MARK: - The overview

struct ElectrodesBox: View {
    @State private var turner: HeadTurner
    @State private var head: CGRect = .zero
    @State private var name: CGRect = .zero
    @Environment(\.accessibilityReduceMotion) private var reduceMotion
    nonisolated private static let space = "electrodes"

    init(set: ElectrodeSet) {
        _turner = State(initialValue: HeadTurner(set: set))
    }

    var body: some View {
        GroupBox {
            VStack(alignment: .leading, spacing: Metrics.Spacing.small) {
                Label {
                    Text("Electrodes")
                } icon: {
                    Image(systemName: "circle.fill").imageScale(.small).foregroundStyle(Colour.teal.color)
                }
                .font(.headline)
                HStack(spacing: Metrics.Head.textGap) {
                    TurningHead(turner: turner)
                        .onGeometryChange(for: CGRect.self) {
                            $0.frame(in: .named(Self.space))
                        } action: {
                            head = $0
                        }
                    // there while nothing is shown too, so that the head keeps its place
                    Color.clear.overlay(alignment: .leading) { details }
                }
                .frame(height: Metrics.Head.box)
                .overlay { line }
                .coordinateSpace(.named(Self.space))
            }
            .padding(Metrics.Spacing.small)
        }
    }

    @ViewBuilder private var details: some View {
        if let shown = turner.shown, let electrode = turner.set.named(shown) {
            VStack(alignment: .leading, spacing: Metrics.Spacing.tight) {
                Text(electrode.name)
                    .font(.title2)
                    .fontWeight(.semibold)
                    .onGeometryChange(for: CGRect.self) {
                        $0.frame(in: .named(Self.space))
                    } action: {
                        name = $0
                    }
                AboutText(text: electrode.about)
            }
            .id(shown)
            .transition(.opacity.combined(with: .offset(x: Metrics.Head.appearShift)))
            .animation(reduceMotion ? nil : .easeOut(duration: Metrics.Head.appear), value: shown)
        } else if turner.chosen == nil {
            Text("Click an electrode to see what it records.")
                .foregroundStyle(.secondary)
        }
    }

    /// From the name of the shown electrode to its dot, while the dot faces the viewer.
    @ViewBuilder private var line: some View {
        if turner.shown != nil, let point = turner.shownPoint, name != .zero {
            let dot = CGPoint(x: head.minX + point.x, y: head.minY + point.y)
            let end = CGPoint(x: name.minX - Metrics.Head.lineGap, y: name.midY)
            let length = max(hypot(end.x - dot.x, end.y - dot.y), 1)
            let start = CGPoint(
                x: dot.x + (end.x - dot.x) / length * Metrics.Head.lineGap,
                y: dot.y + (end.y - dot.y) / length * Metrics.Head.lineGap)  // from the edge of the ring
            Path { path in
                path.move(to: start)
                path.addLine(to: end)
            }
            .stroke(.secondary, style: StrokeStyle(lineWidth: Metrics.Head.line, lineCap: .round))
            .allowsHitTesting(false)
            .accessibilityHidden(true)
        }
    }
}

/// The head of the overview, turned by a drag, an electrode chosen by a click.
struct TurningHead: View {
    let turner: HeadTurner
    @Environment(\.accessibilityReduceMotion) private var reduceMotion

    var body: some View {
        HeadView(
            set: turner.set, dotRadius: Metrics.Head.dot,
            made: { turner.step(by: 0, in: $0) },
            frame: { scene, seconds in
                turner.step(by: seconds, in: scene)
                return turner.moving
            },
            look: turner.look
        )
        .onGeometryChange(for: CGSize.self) {
            $0.size
        } action: {
            turner.size = $0
        }
        .gesture(
            DragGesture(minimumDistance: 0)
                .onChanged { drag in
                    if hypot(drag.translation.width, drag.translation.height) > Metrics.Head.click {
                        turner.drag(to: drag.translation)
                    }
                }
                .onEnded { drag in turner.release(at: drag.location, after: drag.translation) }
        )
        .onContinuousHover { phase in
            switch phase {
            case .active(let location): turner.hover(at: location)
            case .ended: turner.hover(at: nil)
            }
        }
        .pointerStyle(turner.hovered == nil ? .grabIdle : .link)
        .onChange(of: reduceMotion, initial: true) { turner.reduceMotion = reduceMotion }
        .overlay { DotsForVoiceOver(turner: turner) }
    }
}

/// For VoiceOver, a button on each dot that faces the viewer, where the dot is; the pointer goes
/// through to the head under it.
struct DotsForVoiceOver: View {
    let turner: HeadTurner

    var body: some View {
        ZStack {
            ForEach(turner.set.placed) { electrode in
                if let at = turner.point(of: electrode.name) {
                    Color.clear
                        .frame(width: 2 * Metrics.Head.reach, height: 2 * Metrics.Head.reach)
                        .position(at)
                        .accessibilityElement()
                        .accessibilityLabel(electrode.name)
                        .accessibilityAddTraits(.isButton)
                        .accessibilityAction { turner.choose(electrode.name) }
                }
            }
        }
        .allowsHitTesting(false)
    }
}

/// What an electrode records: as it is where it fits, scrolling where it does not, its lower
/// edge fading while more of it lies below.
struct AboutText: View {
    let text: String
    var limit: CGFloat?

    var body: some View {
        let shown = Text(text).foregroundStyle(.secondary).textSelection(.enabled)
            .frame(maxWidth: .infinity, alignment: .leading)
        ViewThatFits(in: .vertical) {
            shown.fixedSize(horizontal: false, vertical: true)
            ScrollView { shown }
                .scrollEdgeEffectStyle(.soft, for: .bottom)
        }
        .frame(maxHeight: limit)
    }
}

// MARK: - The timeline

/// The name of an electrode's track, by a dot of its colour: it opens the popover of the electrode.
/// Under the pointer, and while its popover is open, the name takes the accent colour. An
/// electrode with no place on the head has no dot: it has no colour there to be told by.
struct ElectrodeTrackName: View {
    let set: ElectrodeSet
    let electrode: Electrode
    @State private var open = false
    @State private var hovered = false

    var body: some View {
        Button {
            open.toggle()
        } label: {
            ElectrodeName(set: set, electrode: electrode)
                .foregroundStyle(hovered || open ? AnyShapeStyle(.tint) : AnyShapeStyle(.primary))
        }
        .buttonStyle(.plain)
        .pointerStyle(.link)
        .onHover { hovered = $0 }
        .help("Where \(electrode.name) is, and what it records")
        .popover(isPresented: $open, arrowEdge: .trailing) {
            ElectrodePopover(set: set, electrode: electrode)
        }
    }
}

/// The head, still, turned to one electrode with its ring, the others dimmed; its name and what
/// it records under it. An electrode that may be anywhere, as an auxiliary input, has no place
/// on the head to show: only its name and what it is.
struct ElectrodePopover: View {
    let set: ElectrodeSet
    let electrode: Electrode

    var body: some View {
        VStack(alignment: .leading, spacing: Metrics.Spacing.small) {
            if let point = HeadSpace.point(of: electrode) {
                HeadView(set: set, dotRadius: Metrics.Head.popoverDot) { scene in
                    scene.turn(HeadTurn.facing(simd_normalize(point)))
                    scene.show(chosen: electrode.name)
                    for other in set.placed where other.name != electrode.name {
                        scene.light(other.name, Float(Palette.Head.dimmed))
                    }
                }
                .frame(height: Metrics.Head.popover.height)
                .accessibilityLabel("A head, \(electrode.name) on it")
            }
            ElectrodeName(set: set, electrode: electrode).font(.headline)
            AboutText(text: electrode.about, limit: Metrics.Head.popoverText)
        }
        .padding()
        .frame(width: Metrics.Head.popover.width)
    }
}

/// The name of an electrode, by a dot of the colour it has on the head; without one when it has
/// no place there.
struct ElectrodeName: View {
    let set: ElectrodeSet
    let electrode: Electrode

    var body: some View {
        if electrode.position == nil {
            Text(electrode.name)
        } else {
            Label {
                Text(electrode.name)
            } icon: {
                Image(systemName: "circle.fill").imageScale(.small)
                    .foregroundStyle(set.colours[electrode.name] ?? .gray)
            }
        }
    }
}
