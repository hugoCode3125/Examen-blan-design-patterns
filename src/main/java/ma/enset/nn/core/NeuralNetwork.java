package ma.enset.nn.core;

import ma.enset.nn.activation.ActivationFunction;
import ma.enset.nn.layer.Layer;
import ma.enset.nn.observer.NetworkObserver;
import ma.enset.nn.security.Secured;
import ma.enset.nn.state.ConstructionState;
import ma.enset.nn.state.NetworkState;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.Objects;
import java.util.Random;
import java.util.function.UnaryOperator;

/**
 * Réseau de neurones entièrement connecté.
 * Le traitement des opérations fit / train / predict est délégué à son état courant (State).
 * Les changements d'état notifient les observateurs (Observer).
 */
public class NeuralNetwork {

    private final String name;
    private final List<Layer> layers;
    private final List<Connection> connections = new ArrayList<>();
    private final List<NetworkObserver> observers = new ArrayList<>();
    private final Random random;

    private NetworkState state;
    private int epochsTrained;
    private double lastLoss;

    public NeuralNetwork(String name, List<Layer> layers, long seed) {
        if (name == null || name.isBlank()) {
            throw new IllegalArgumentException("Le nom du réseau ne peut pas être vide");
        }
        if (layers == null || layers.size() < 2) {
            throw new IllegalArgumentException("Un réseau doit contenir au moins deux couches");
        }
        this.name = name;
        this.layers = new ArrayList<>(layers);
        this.random = new Random(seed);
        this.state = new ConstructionState();
    }

    public String getName() {
        return name;
    }

    public List<Layer> getLayers() {
        return Collections.unmodifiableList(layers);
    }

    public Layer getLayer(int index) {
        return layers.get(index);
    }

    public List<Connection> getConnections() {
        return Collections.unmodifiableList(connections);
    }

    public int getConnectionCount() {
        return connections.size();
    }

    public NetworkState getState() {
        return state;
    }

    public String getStateName() {
        return state.name();
    }

    public int getEpochsTrained() {
        return epochsTrained;
    }

    public double getLastLoss() {
        return lastLoss;
    }

    public void addObserver(NetworkObserver observer) {
        if (observer != null && !observers.contains(observer)) {
            observers.add(observer);
        }
    }

    public void removeObserver(NetworkObserver observer) {
        observers.remove(observer);
    }

    public void changeState(NetworkState newState) {
        if (newState == null) {
            throw new IllegalArgumentException("Le nouvel état ne peut pas être nul");
        }
        NetworkState previous = this.state;
        this.state = newState;
        notifyObservers(previous.name(), newState.name());
    }

    private void notifyObservers(String previousState, String newState) {
        for (NetworkObserver observer : new ArrayList<>(observers)) {
            observer.onStateChanged(this, previousState, newState);
        }
    }

    @Secured(roles = {"USER", "ADMIN"})
    public void fit() {
        state.fit(this);
    }

    @Secured(roles = {"ADMIN"})
    public void train(List<TrainingSample> samples, int epochs, double learningRate) {
        state.train(this, samples, epochs, learningRate);
    }

    @Secured(roles = {"USER", "ADMIN"})
    public double[] predict(double[] input) {
        return state.predict(this, input);
    }

    /**
     * Crée les connexions entièrement connectées entre couches successives
     * et initialise les poids dans [0, 1] ainsi que les biais.
     */
    public void initializeConnections() {
        connections.clear();
        for (Layer layer : layers) {
            for (Neuron neuron : layer.neurons()) {
                neuron.clearConnections();
                neuron.setOutput(0.0);
            }
        }

        for (int l = 0; l < layers.size() - 1; l++) {
            List<Neuron> sources = layers.get(l).neurons();
            List<Neuron> destinations = layers.get(l + 1).neurons();
            for (Neuron source : sources) {
                for (Neuron destination : destinations) {
                    double weight = random.nextDouble();
                    connections.add(new Connection(source, destination, weight));
                }
            }
        }

        for (int l = 1; l < layers.size(); l++) {
            for (Neuron neuron : layers.get(l).neurons()) {
                neuron.setBias((random.nextDouble() - 0.5) * 0.2);
            }
        }

        epochsTrained = 0;
        lastLoss = 0.0;
    }

    /**
     * Enveloppe une couche avec un décorateur sans modifier son code.
     */
    public Layer decorateLayer(int index, UnaryOperator<Layer> decorator) {
        Objects.checkIndex(index, layers.size());
        Objects.requireNonNull(decorator, "Le décorateur ne peut pas être nul");
        Layer decorated = decorator.apply(layers.get(index));
        if (decorated == null) {
            throw new IllegalArgumentException("Le décorateur a retourné une couche nulle");
        }
        layers.set(index, decorated);
        return decorated;
    }

    /**
     * Propagation avant à travers toutes les couches.
     */
    public double[] forward(double[] input) {
        if (input == null) {
            throw new IllegalArgumentException("Le vecteur d'entrée ne peut pas être nul");
        }
        double[] current = input.clone();
        for (Layer layer : layers) {
            current = layer.forward(current);
        }
        return current.clone();
    }

    /**
     * Rétropropagation du gradient sur les connexions et les biais.
     * Appelée uniquement par TrainingState.
     */
    public void trainInternal(List<TrainingSample> samples, int epochs, double learningRate) {
        if (samples == null || samples.isEmpty()) {
            throw new IllegalArgumentException("Le jeu d'entraînement ne peut pas être vide");
        }
        if (epochs <= 0) {
            throw new IllegalArgumentException("Le nombre d'époques doit être strictement positif");
        }
        if (learningRate <= 0.0) {
            throw new IllegalArgumentException("Le taux d'apprentissage doit être strictement positif");
        }
        if (connections.isEmpty()) {
            throw new IllegalStateException("Les connexions ne sont pas initialisées : appeler fit()");
        }

        int inputSize = layers.get(0).size();
        int outputSize = layers.get(layers.size() - 1).size();
        for (TrainingSample sample : samples) {
            if (sample.input() == null || sample.input().length != inputSize) {
                throw new IllegalArgumentException("Chaque entrée doit contenir " + inputSize + " valeurs");
            }
            if (sample.target() == null || sample.target().length != outputSize) {
                throw new IllegalArgumentException("Chaque cible doit contenir " + outputSize + " valeurs");
            }
        }

        int layerCount = layers.size();
        for (int epoch = 0; epoch < epochs; epoch++) {
            double totalLoss = 0.0;
            for (TrainingSample sample : samples) {
                double[] output = forward(sample.input());
                double[][] deltas = new double[layerCount][];
                deltas[layerCount - 1] = new double[outputSize];

                Layer outputLayer = layers.get(layerCount - 1);
                boolean softmaxOutput = isVectorWise(outputLayer);
                for (int i = 0; i < outputSize; i++) {
                    double diff = output[i] - sample.target()[i];
                    if (softmaxOutput) {
                        deltas[layerCount - 1][i] = diff;
                        totalLoss += -sample.target()[i] * Math.log(Math.max(output[i], 1e-15));
                    } else {
                        double derivative = outputLayer.neurons().get(i)
                                .getActivationFunction().derivative(output[i]);
                        deltas[layerCount - 1][i] = diff * derivative;
                        totalLoss += 0.5 * diff * diff;
                    }
                }

                for (int l = layerCount - 2; l >= 1; l--) {
                    List<Neuron> neurons = layers.get(l).neurons();
                    deltas[l] = new double[neurons.size()];
                    for (int i = 0; i < neurons.size(); i++) {
                        Neuron neuron = neurons.get(i);
                        double propagated = 0.0;
                        for (Connection connection : neuron.getOutgoingConnections()) {
                            int destinationIndex = connection.getDestination().getIndex();
                            propagated += connection.getWeight() * deltas[l + 1][destinationIndex];
                        }
                        deltas[l][i] = propagated
                                * neuron.getActivationFunction().derivative(neuron.getOutput());
                    }
                }

                for (int l = 1; l < layerCount; l++) {
                    List<Neuron> neurons = layers.get(l).neurons();
                    for (int i = 0; i < neurons.size(); i++) {
                        Neuron neuron = neurons.get(i);
                        double delta = deltas[l][i];
                        for (Connection connection : neuron.getIncomingConnections()) {
                            double updatedWeight = connection.getWeight()
                                    - learningRate * delta * connection.getSource().getOutput();
                            connection.setWeight(updatedWeight);
                        }
                        neuron.setBias(neuron.getBias() - learningRate * delta);
                    }
                }
            }
            epochsTrained++;
            lastLoss = totalLoss / samples.size();
        }
    }

    private boolean isVectorWise(Layer layer) {
        List<Neuron> neurons = layer.neurons();
        if (neurons.isEmpty()) {
            return false;
        }
        ActivationFunction first = neurons.get(0).getActivationFunction();
        if (!first.isVectorWise()) {
            return false;
        }
        for (Neuron neuron : neurons) {
            if (neuron.getActivationFunction() != first) {
                return false;
            }
        }
        return true;
    }
}
