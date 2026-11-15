import SwiftUI

struct EncyclopediaListView: View {
    @ObservedObject private var catalog = SpeciesCatalogService.shared

    @State private var searchText = ""
    @State private var selectedCategory = "All"
    @State private var threatenedOnly = false
    @State private var hazardousOnly = false
    @State private var selectedTaxon: Taxon?

    private var filteredTaxa: [Taxon] {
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

                List(filteredTaxa) { taxon in
                    Button {
                        selectedTaxon = taxon
                    } label: {
                        taxonRow(taxon)
                    }
                    .buttonStyle(.plain)
                }
                .listStyle(.insetGrouped)
            }
            .navigationTitle("Field Guide")
            .searchable(text: $searchText, prompt: "Search English, 中文, Scientific or Family...")
            .sheet(item: $selectedTaxon) { taxon in
                SpeciesDetailSheetView(species: taxon, prediction: nil, capturedImage: nil)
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

    private func taxonRow(_ taxon: Taxon) -> some View {
        HStack(spacing: 14) {
            ZStack {
                RoundedRectangle(cornerRadius: 14, style: .continuous)
                    .fill(
                        LinearGradient(
                            colors: [taxon.primaryColor, taxon.secondaryColor],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        )
                    )
                    .frame(width: 56, height: 56)
                Image(systemName: taxon.heroSymbol)
                    .font(.title3.weight(.bold))
                    .foregroundColor(.white)
            }

            VStack(alignment: .leading, spacing: 3) {
                HStack(spacing: 6) {
                    Text(taxon.commonName)
                        .font(.subheadline.weight(.bold))
                        .lineLimit(1)
                    Spacer()
                    if taxon.tier == .tier2 {
                        Text("T2")
                            .font(.caption2.weight(.semibold))
                            .padding(.horizontal, 5)
                            .padding(.vertical, 2)
                            .background(Color.secondary.opacity(0.2), in: Capsule())
                            .foregroundColor(.secondary)
                    }
                    Text(taxon.iucnStatus.rawValue)
                        .font(.caption2.weight(.heavy))
                        .padding(.horizontal, 6)
                        .padding(.vertical, 2)
                        .background(taxon.iucnStatus.badgeColor, in: Capsule())
                        .foregroundColor(.white)
                }

                Text("\(taxon.chineseName) • \(taxon.scientificName)")
                    .font(.caption)
                    .foregroundColor(.secondary)
                    .lineLimit(1)

                HStack(spacing: 8) {
                    Text(taxon.taxonomy.family)
                        .font(.caption2.weight(.medium))
                        .foregroundColor(.blue)
                    Text("• \(taxon.depthRangeMeters)")
                        .font(.caption2)
                        .foregroundColor(.secondary)
                    if taxon.hazardLevel != .harmless {
                        Text("• \(taxon.hazardLevel.rawValue)")
                            .font(.caption2.weight(.bold))
                            .foregroundColor(taxon.hazardLevel.color)
                    }
                }
            }
        }
        .padding(.vertical, 4)
    }
}
