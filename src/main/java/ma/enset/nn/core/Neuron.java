package ma.enset.nn.core;

import ma.enset.nn.activation.ActivationFunction;

import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

/**
 * Neurone : effectue la somme pondérée de ses entrées, ajoute son biais
 * puis applique sa fonction d'activation.
 */
public class Neuron {

    private final int index;
    private final String name;
    private final ActivationFunction activationFunction;
    private final List<Connection> incomingConnections = new ArrayList<>();
    private final List<Connection> outgoingConnections = new ArrayList<>();
    private double bias;
    private double output;

    public Neuron(int index, String name, ActivationFunction activationFunction, double bias) {
        this.index = index;
        this.name = name;
        this.activationFunction = activationFunction;
        this.bias = bias;
    }

    public double computeRawSum() {
        double sum = bias;
        for (Connection connection : incomingConnections) {
            sum += connection.getSource().getOutput() * connection.getWeight();
        }
        return sum;
    }

    void addIncoming(Connection connection) {
        incomingConnections.add(connection);
    }

    void addOutgoing(Connection connection) {
        outgoingConnections.add(connection);
    }

    void clearConnections() {
        incomingConnections.clear();
        outgoingConnections.clear();
    }

    public int getIndex() {
        return index;
    }

    public String getName() {
        return name;
    }

    public ActivationFunction getActivationFunction() {
        return activationFunction;
    }

    public double getBias() {
        return bias;
    }

    public void setBias(double bias) {
        this.bias = bias;
    }

    public double getOutput() {
        return output;
    }

    public void setOutput(double output) {
        this.output = output;
    }

    public List<Connection> getIncomingConnections() {
        return Collections.unmodifiableList(incomingConnections);
    }

    public List<Connection> getOutgoingConnections() {
        return Collections.unmodifiableList(outgoingConnections);
    }
}
