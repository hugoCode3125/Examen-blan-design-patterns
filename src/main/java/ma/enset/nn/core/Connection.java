package ma.enset.nn.core;

/**
 * Connexion orientée entre un neurone source et un neurone destination, pondérée par W.
 * Le poids W est un réel compris dans l'intervalle [0, 1] à l'initialisation.
 */
public class Connection {

    private final Neuron source;
    private final Neuron destination;
    private double weight;

    public Connection(Neuron source, Neuron destination, double weight) {
        if (weight < 0.0 || weight > 1.0) {
            throw new IllegalArgumentException("Le poids doit être compris entre 0 et 1");
        }
        this.source = source;
        this.destination = destination;
        this.weight = weight;
        source.addOutgoing(this);
        destination.addIncoming(this);
    }

    public Neuron getSource() {
        return source;
    }

    public Neuron getDestination() {
        return destination;
    }

    public double getWeight() {
        return weight;
    }

    /**
     * Met à jour le poids pendant l'apprentissage.
     * Le poids initial est dans [0, 1] ; la rétropropagation peut ensuite l'ajuster librement.
     */
    public void setWeight(double weight) {
        this.weight = weight;
    }
}
