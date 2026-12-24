//! kekule glue: molecules from connection tables and SMILES, perception, and
//! Ash charges.

use kekule::molecule::{Atom, BondOrder, Element, Molecule, MoleculeEditor};
use kekule::molfile::{MolfileBondOrder, MolfileDocument};
use kekule::perception::aromaticity::{perceive_aromaticity, AromaticityModel, AromaticityOptions};
use kekule_nagl::{NaglModel, NaglSource};
use kekule_openff::{ChargeSource, ForceField};

use super::graph::LabeledGraph;
use super::output::BondRecord;
use super::Skip;

/// Element, formal charge and bond table of a molecule as a file states it,
/// before any kekule interpretation. Atom indices are 0-based file order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ConnectionTable {
    /// Atomic numbers.
    pub(crate) elements: Vec<u8>,
    /// Formal charges, e.
    pub(crate) formal_charges: Vec<i8>,
    /// Bonds `(i, j, order)` with `i < j`, in file order.
    pub(crate) bonds: Vec<(usize, usize, BondOrder)>,
}

impl ConnectionTable {
    /// Reads elements, formal charges (including `M  CHG`) and bonds from a
    /// parsed molfile. Coordinates are read separately with
    /// [`raw_positions`], unscaled.
    pub(crate) fn from_molfile(document: &MolfileDocument) -> Result<Self, Skip> {
        let mut elements = Vec::with_capacity(document.atoms().len());
        let mut formal_charges = Vec::with_capacity(document.atoms().len());
        for (index, atom) in document.atoms().iter().enumerate() {
            let element = Element::from_symbol(atom.symbol()).ok_or_else(|| {
                Skip::new(
                    "molfile: unknown element",
                    format!("Atom {index} has the unknown symbol {:?}.", atom.symbol()),
                )
            })?;
            if atom.radical().is_some() {
                return Err(Skip::new(
                    "molfile: radical",
                    format!("Atom {index} declares a radical."),
                ));
            }
            let charge = i8::try_from(atom.formal_charge()).map_err(|_| {
                Skip::new(
                    "molfile: formal charge out of range",
                    format!("Atom {index} has formal charge {}.", atom.formal_charge()),
                )
            })?;
            elements.push(element.atomic_number());
            formal_charges.push(charge);
        }
        let mut bonds = Vec::with_capacity(document.bonds().len());
        for bond in document.bonds() {
            let [a, b] = bond.atoms();
            let order = match bond.order() {
                MolfileBondOrder::Single => BondOrder::Single,
                MolfileBondOrder::Double => BondOrder::Double,
                MolfileBondOrder::Triple => BondOrder::Triple,
                other => {
                    return Err(Skip::new(
                        "molfile: unsupported bond order",
                        format!("Bond {a}-{b} has order {other:?}; only Kekule orders are read."),
                    ))
                }
            };
            bonds.push((a.min(b), a.max(b), order));
        }
        Ok(Self {
            elements,
            formal_charges,
            bonds,
        })
    }

    /// Number of atoms.
    pub(crate) fn atom_count(&self) -> usize {
        self.elements.len()
    }

    /// Sum of the formal charges, e.
    pub(crate) fn formal_charge(&self) -> i64 {
        self.formal_charges.iter().map(|&q| i64::from(q)).sum()
    }

    /// Element-labelled connectivity graph (bond orders ignored).
    pub(crate) fn graph(&self) -> LabeledGraph {
        LabeledGraph::new(
            self.elements.iter().map(|&z| u32::from(z)).collect(),
            self.bonds.iter().map(|&(a, b, _)| (a, b)),
        )
    }

    /// Builds a kekule molecule in file atom order. Hydrogen counts are
    /// inferred by the valence model, so [`perceive`] rejects a table that
    /// leaves an atom short of hydrogens.
    pub(crate) fn to_molecule(&self) -> Result<Molecule, Skip> {
        let mut editor = MoleculeEditor::new();
        let mut ids = Vec::with_capacity(self.atom_count());
        for (index, (&z, &q)) in self.elements.iter().zip(&self.formal_charges).enumerate() {
            let element = Element::from_atomic_number(z).ok_or_else(|| {
                Skip::new(
                    "build: unknown element",
                    format!("Atom {index} has Z = {z}."),
                )
            })?;
            let id = editor
                .add_atom(Atom::new(element).with_formal_charge(q))
                .map_err(|e| Skip::new("build: atom rejected", e.to_string()))?;
            ids.push(id);
        }
        for &(a, b, order) in &self.bonds {
            editor
                .add_bond(ids[a], ids[b], order)
                .map_err(|e| Skip::new("build: bond rejected", e.to_string()))?;
        }
        editor.finish().map_err(|e| {
            Skip::new(
                "build: not one connected molecule",
                format!("The connection table does not form one molecule: {e}"),
            )
        })
    }

    /// The perceived molecule and its topology, in file atom order.
    pub(crate) fn perceived(&self) -> Result<(Molecule, Topology), Skip> {
        let mut molecule = self.to_molecule()?;
        perceive(&mut molecule)?;
        let topology = Topology::of(&molecule)?;
        if topology.elements != self.elements || topology.formal_charges != self.formal_charges {
            return Err(Skip::new(
                "build: atom order",
                "The molecule does not keep the file's atom order.",
            ));
        }
        Ok((molecule, topology))
    }
}

/// Coordinates of a molfile's atoms exactly as written (no unit scaling).
pub(crate) fn raw_positions(document: &MolfileDocument) -> Vec<[f64; 3]> {
    document
        .atoms()
        .iter()
        .map(|atom| {
            let p = atom.position();
            [p.x, p.y, p.z]
        })
        .collect()
}

/// Installs kekule's default perception, then MDL aromaticity (the OpenFF
/// `OEAroModel_MDL` profile), and checks that every hydrogen is explicit.
pub(crate) fn perceive(molecule: &mut Molecule) -> Result<(), Skip> {
    molecule
        .perceive()
        .map_err(|e| Skip::new("perception", e.to_string()))?;
    let options = AromaticityOptions::for_molecule(molecule);
    perceive_aromaticity(molecule, AromaticityModel::Mdl, options)
        .map_err(|e| Skip::new("perception: aromaticity", e.to_string()))?;
    for id in molecule.atom_ids() {
        if molecule.implicit_hydrogens(id) != Some(0) {
            return Err(Skip::new(
                "perception: implicit hydrogens",
                format!("Atom {} lacks explicit hydrogens.", id.index()),
            ));
        }
    }
    Ok(())
}

/// A molecule from a SMILES string with all hydrogens explicit (appended
/// after the heavy atoms by kekule), perceived as by [`perceive`].
pub(crate) fn molecule_from_smiles(smiles: &str) -> Result<Molecule, Skip> {
    let mut components = kekule::smiles::to_molecules(smiles)
        .map_err(|e| Skip::new("smiles: parse", e.to_string()))?;
    if components.len() != 1 {
        return Err(Skip::new(
            "smiles: not one molecule",
            format!("The SMILES has {} components.", components.len()),
        ));
    }
    let mut molecule = components.remove(0);
    molecule
        .perceive()
        .map_err(|e| Skip::new("smiles: perception", e.to_string()))?;
    molecule
        .add_hydrogens(Default::default())
        .map_err(|e| Skip::new("smiles: add hydrogens", e.to_string()))?;
    perceive(&mut molecule)?;
    Ok(molecule)
}

/// Elements, formal charges and bonds (with MDL aromaticity flags) of a
/// perceived molecule, in its atom order.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Topology {
    /// Atomic numbers.
    pub(crate) elements: Vec<u8>,
    /// Formal charges, e.
    pub(crate) formal_charges: Vec<i8>,
    /// Bonds in output form.
    pub(crate) bonds: Vec<BondRecord>,
}

impl Topology {
    /// Reads the topology of a molecule perceived by [`perceive`].
    pub(crate) fn of(molecule: &Molecule) -> Result<Self, Skip> {
        let aromaticity = molecule.perception().aromaticity().ok_or_else(|| {
            Skip::new(
                "perception: aromaticity",
                "Aromaticity was not perceived before reading the topology.",
            )
        })?;
        let mut elements = Vec::with_capacity(molecule.atom_count());
        let mut formal_charges = Vec::with_capacity(molecule.atom_count());
        for (_, atom) in molecule.atoms() {
            elements.push(atom.element().atomic_number());
            formal_charges.push(atom.formal_charge());
        }
        let mut bonds = Vec::with_capacity(molecule.bond_count());
        for (id, bond) in molecule.bonds() {
            let (a, b) = bond.endpoints();
            let (a, b) = (a.index().min(b.index()), a.index().max(b.index()));
            let order = match bond.order() {
                BondOrder::Single => 1,
                BondOrder::Double => 2,
                BondOrder::Triple => 3,
                _ => 4,
            };
            bonds.push(BondRecord(a, b, order, aromaticity.bond_is_aromatic(id)));
        }
        Ok(Self {
            elements,
            formal_charges,
            bonds,
        })
    }

    /// Element-labelled connectivity graph (bond orders ignored).
    pub(crate) fn graph(&self) -> LabeledGraph {
        LabeledGraph::new(
            self.elements.iter().map(|&z| u32::from(z)).collect(),
            self.bonds.iter().map(|bond| (bond.0, bond.1)),
        )
    }
}

/// The Ash charge model, with the force field that some datasets need.
#[derive(Debug)]
pub(crate) struct Charger {
    model: NaglModel,
    force_field: Option<ForceField>,
}

impl Charger {
    /// Ash alone.
    pub(crate) fn ash() -> Result<Self, String> {
        let model = NaglModel::ash().map_err(|e| format!("Cannot load the Ash model: {e}"))?;
        Ok(Self {
            model,
            force_field: None,
        })
    }

    /// Ash behind kekule's bundled Rosemary force field. Rosemary rejects
    /// molecules it has no parameters for (siloxanes, some iminium ions) and
    /// has library charges for a few small ions; both decide the datasets.
    pub(crate) fn rosemary() -> Result<Self, String> {
        let force_field =
            ForceField::rosemary().map_err(|e| format!("Cannot compile Rosemary: {e}"))?;
        Ok(Self {
            force_field: Some(force_field),
            ..Self::ash()?
        })
    }

    /// The NAGL model file name.
    pub(crate) fn model_file(&self) -> &str {
        self.model.identity().model_file()
    }

    /// The charges (e) of an explicit-hydrogen molecule in its atom order and
    /// where they come from: `lookup`, `inference` or `library`.
    pub(crate) fn charges(&self, molecule: &Molecule) -> Result<(Vec<f64>, &'static str), Skip> {
        let Some(force_field) = &self.force_field else {
            let assigned = self
                .model
                .assign_charges(molecule)
                .map_err(|e| refusal(format!("{:?}", e.kind()), &e))?;
            let source = match assigned.source() {
                NaglSource::Lookup { .. } => "lookup",
                NaglSource::Inference => "inference",
                _ => "other",
            };
            return Ok((assigned.charges().value().clone(), source));
        };
        let assigned = force_field
            .parameterize_molecule(molecule.clone(), &self.model)
            .map_err(|e| refusal(format!("{:?}", e.kind()), &e))?;
        let source = match assigned.charge_sources()[0] {
            ChargeSource::Lookup { .. } => "lookup",
            ChargeSource::Inference { .. } => "inference",
            ChargeSource::Library { .. } => "library",
            _ => "other",
        };
        Ok((assigned.charges().value().clone(), source))
    }
}

/// The skip of a molecule that kekule gives no charges, with the error `kind`.
fn refusal(kind: String, error: &(dyn std::error::Error + 'static)) -> Skip {
    Skip::new(
        format!("parameterize: {kind}"),
        kekule::diagnostics::ErrorChain::new(error).to_string(),
    )
}
