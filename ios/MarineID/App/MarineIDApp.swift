import SwiftUI

struct MainTabView: View {
    var body: some View {
        TabView {
            CameraIdentifyView()
                .tabItem {
                    Label("Identify", systemImage: "camera.viewfinder")
                }

            EncyclopediaListView()
                .tabItem {
                    Label("Marine Guide", systemImage: "fish.fill")
                }

            SightingsLogbookView()
                .tabItem {
                    Label("Logbook", systemImage: "book.closed.fill")
                }
        }
        .tint(.cyan)
    }
}

@main
struct MarineIDApp: App {
    var body: some Scene {
        WindowGroup {
            MainTabView()
        }
    }
}
