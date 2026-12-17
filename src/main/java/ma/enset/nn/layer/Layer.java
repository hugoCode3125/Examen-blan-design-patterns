package ma.enset.nn.layer;

import ma.enset.nn.core.Neuron;

import java.util.List;

/**
 * Composant commun pour les couches du réseau.
 * Peut être décoré pour ajouter des fonctionnalités sans modifier les couches concrètes.
 */
public interface Layer {

    String name();

    List<Neuron> neurons();

    double[] forward(double[] input);

    double[] lastOutput();

    default int size() {
        return neurons().size();
    }
}
