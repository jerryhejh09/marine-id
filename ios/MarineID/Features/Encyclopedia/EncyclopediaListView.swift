import SwiftUI

struct EncyclopediaListView: View {
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var searchText = ""
    @State private var selectedCategory = "All"
    @State private var threatenedOnly = false
    @State private var hazardousOnly = false
    @State private var selectedSpecies: MarineSpecies?

    private var filteredSpecies: [MarineSpecies] {
        catalog.filterSpecies(
            query: searchText,
            category: selectedCategory,
            threatenedOnly: threatenedOnly,
            hazardousOnly: hazardousOnly
        )
    }

    var body: some View {
        NavigationStack {
            VStack(spacing: 0) {
                filterBar
                    .padding(.vertical, 10)
                    .background(Color(.systemBackground))

                List(filteredSpecies) { sp in
                    Button {
                        selectedSpecies = sp
                    } label: {
                        speciesRow(sp)
                    }
                    .buttonStyle(.plain)
                }
                .listStyle(.insetGrouped)
            }
            .navigationTitle("Marine Guide")
            .searchable(text: $searchText, prompt: "Search English, 中文, Scientific or Family...")
            .sheet(item: $selectedSpecies) { sp in
                SpeciesDetailSheetView(species: sp, prediction: nil, capturedImage: nil)
            }
        }
    }

    private var filterBar: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 8) {
                ForEach(catalog.categories, id: \.self) { category in
                    let isSelected = (selectedCategory == category)
                    Button {
                        selectedCategory = category
                    } label: {
                        Text(category)
                            .font(.caption.weight(.semibold))
                            .padding(.horizontal, 12)
                            .padding(.vertical, 6)
                            .background(isSelected ? Color.blue : Color(.secondarySystemFill), in: Capsule())
                            .foregroundColor(isSelected ? .white : .primary)
                    }
                }

                Divider().frame(height: 20)

                Button {
                    threatenedOnly.toggle()
                } label: {
                    Label("Threatened (IUCN)", systemImage: "exclamationmark.shield.fill")
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(threatenedOnly ? Color.orange : Color(.secondarySystemFill), in: Capsule())
                        .foregroundColor(threatenedOnly ? .white : .primary)
                }

                Button {
                    hazardousOnly.toggle()
                } label: {
                    Label("Venomous / Caution", systemImage: "exclamationmark.triangle.fill")
                        .font(.caption.weight(.semibold))
                        .padding(.horizontal, 12)
                        .padding(.vertical, 6)
                        .background(hazardousOnly ? Color.red : Color(.secondarySystemFill), in: Capsule())
                        .foregroundColor(hazardousOnly ? .white : .primary)
                }
            }
            .padding(.horizontal, 16)
        }
    }

    private func speciesRow(_ sp: MarineSpecies) -> some View {
        HStack(spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [sp.primaryColor, sp.secondaryColor],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 56, height: 56)
                Image(systemName: sp.heroSymbol)
                    .font(.title3.weight(.bold))
                    .foregroundColor(.white)
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(sp.commonName)
                        .font(.subheadline.weight(.bold))
                        .lineLimit(1)
                    Spacer()
                    Text(sp.iucnStatus.rawValue)
                        .font(.caption2.weight(.heavy))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(sp.iucnStatus.badgeColor, in: Capsule())
                        .foregroundColor(.white)
                }

                Text("\(sp.chineseName) • \(sp.scientificName)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                HStack(spacing: 8) {
                    Text(sp.taxonomy.family)
                        .font(.caption2.weight(.medium))
                        .foregroundColor(.blue)
                    Text("• \(sp.depthRangeMeters)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    if sp.hazardLevel != .harmless {
                        Text("• \(sp.hazardLevel.rawValue)")
                            .font(.caption2.weight(.bold))
                            .foregroundColor(sp.hazardLevel.color)
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }
}
