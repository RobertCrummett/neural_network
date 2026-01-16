#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#if !defined(M_PI)
#define M_PI (4.0f * atanf(1.0f))
#endif

#define TRAINING_STEPS 50
#define INPUT_SIZE     20
#define OUTPUT_SIZE    10

#define ASSERT(x,msg) do { if (!(x)) { fprintf(stderr, "%s", (msg)); abort(); } } while (0)

typedef enum {
	OP_NONE = 0, /* OP_NONE is zero so constants can be initialized easily. */
	OP_ADD,
	OP_MUL,
	OP_SUB,
	OP_TANH,
	OP_RELU,
	OP_LEAKY_RELU,
} OpType;

typedef struct node_t {
	float data;
	float grad;
	OpType op;
	struct node_t *lhs; /* Parent node. */
	struct node_t *rhs; /* Parent node. */
} node_t;

#define MAX_STACK_SIZE 1024
static struct {
	node_t nodes[MAX_STACK_SIZE];
	unsigned count;
} stack = {0}; /* Zero default for all parameters. */

/* This is how we 'allocate' memory for the network nodes. This can fail if we overflow static memory. */
node_t *push_node_on_stack(void) {
	ASSERT(stack.count != MAX_STACK_SIZE, "push_node_on_stack: the stack is full\n");
	return stack.nodes + stack.count++;
}

node_t *create_constant_node(float data) {
	node_t *node = push_node_on_stack();

	node->data = data;

	/* The node should be zero initialized, so the following lines are unnecessary. */
	/* node->op = OP_NONE;
	   node->lhs = NULL;
	   node->rhs = NULL; */

	return node;
}

node_t *create_addition_node(node_t *a, node_t *b) {
	node_t *node = push_node_on_stack();

	node->data = a->data + b->data; /* Implicit forward pass. */
	node->op = OP_ADD;
	node->lhs = a;
	node->rhs = b;

	return node;
}

node_t *create_multiplication_node(node_t *a, node_t *b) {
	node_t *node = push_node_on_stack();

	node->data = a->data * b->data; /* Implicit forward pass. */
	node->op = OP_MUL;
	node->lhs = a;
	node->rhs = b;

	return node;
}

node_t *create_subtraction_node(node_t *a, node_t *b) {
	node_t *node = push_node_on_stack();

	node->data = a->data - b->data; /* Implicit forward pass. */
	node->op = OP_SUB;
	node->lhs = a;
	node->rhs = b;

	return node;
}

node_t *create_tanh_node(node_t *x) {
	node_t *node = push_node_on_stack();

	node->data = tanhf(x->data); /* Implicit forward pass. */
	node->op = OP_TANH;
	node->lhs = x;

	return node;
}

node_t *create_relu_node(node_t *x) {
	node_t *node = push_node_on_stack();

	node->data = (x->data > 0.0f) ? x->data : 0.0f; /* Implicit forward pass. */
	node->op = OP_RELU;
	node->lhs = x;

	return node;
}

node_t *create_leaky_relu_node(node_t *x) {
	node_t *node = push_node_on_stack();

	node->data = (x->data > 0.0f) ? x->data : 0.1f * x->data; /* Implicit forward pass. */
	node->op = OP_LEAKY_RELU;
	node->lhs = x;

	return node;
}

void update_gradients(void) {
	/* Gradients are updated by propagating backwards (from chrildren to parents)
	 * through the computational graph. There are no explicit checks right now
	 * for cycles. TODO */
	node_t *p = stack.nodes;

	/* Reset gradients for the entire stack every backpropagation. */
	for (unsigned i = 0; i < stack.count; i++) {
		(p++)->grad = 0.0f;
	}
	/* Here p points at index stack.count of the array stack.nodes. */
	
	/* Seed the gradient at the final node. */
	(--p)->grad = 1.0f;

	/* Propagate gradient backwards through the graph. */
	for (unsigned i = stack.count - 1; i < stack.count; i--, p-- /* Update pointer here. */) {
		switch (p->op) {
			case OP_ADD:
				p->lhs->grad += p->grad;
				p->rhs->grad += p->grad;
				break;
			case OP_MUL:
				p->lhs->grad += p->rhs->data * p->grad;
				p->rhs->grad += p->lhs->data * p->grad;
				break;
			case OP_SUB:
				p->lhs->grad += p->grad;
				p->rhs->grad -= p->grad;
				break;
			case OP_TANH:
				p->lhs->grad += (1.0f - p->data * p->data) * p->grad;
				break;
			case OP_RELU:
				p->lhs->grad += (p->data > 0.0f) * p->grad;
				break;
			case OP_LEAKY_RELU:
				p->lhs->grad += (p->data > 0.0f) ? p->grad : 0.1f * p->grad;
				break;
			case OP_NONE: break; /* Either 1.0f (start node) or 0.0f (not start node) */
			default: fprintf(stderr, "update_gradients: OP not supported\n"); break;
		}
	}
	/* Here p points at index -1 of the array stack.nodes. */
}

unsigned mark_stack(void) {
	return stack.count; /* This is easy way to mark temporary nodes. May need more sophisticated form later. */
}

void pop_node_off_stack(void) {
	if (stack.count) {
		stack.nodes[--stack.count] = (node_t){0};
	}
	/* Otherwise the stack is empty. */
}

void pop_stack_to_mark(unsigned mark) {
	/* No infinite loop is possible because if stack is empty the condition will be false. */
	while (mark < stack.count) {
		pop_node_off_stack();
	}
}

void pop_entire_stack(void) {
	while (stack.count) {
		pop_node_off_stack();
	} 
}

node_t *create_random_uniform_node(void) {
	float u = (float)rand() / RAND_MAX; /* Uniform distribution on unit interval. */
	return create_constant_node(u);
}

node_t *create_random_gaussian_node(void) {
	/* Should be iid. */
	float u1 = (float)rand() / RAND_MAX; /* Uniform distribution on unit interval. */
	float u2 = (float)rand() / RAND_MAX; /* Uniform distribution on unit interval. */

	/* Standard normal random variable by Box-Muller transform. */
	float n = sqrtf(-2.0f * logf(u1)) * sinf(2.0f * M_PI * u2);
	return create_constant_node(n);
}

node_t *create_array_with_function(unsigned size, node_t *(*create_node)(void)) {
	node_t *first = NULL;
	if (size) {
		first = create_node();
		for (unsigned i = 1; i < size; i++) {
			node_t *temp = create_node(); /* Node initializer. */
		}
	}
	return first;
}

node_t *create_zero_node(void) { return create_constant_node(0.0f); }

node_t *create_constant_array(unsigned size, float data) {
	node_t *array = create_array_with_function(size, create_zero_node);
	for (unsigned i = 0; i < size; i++) {
		array[i].data = data; /* Reassign data value after initialization. */
	}
	return array;
}

node_t *create_random_uniform_array(unsigned size) {
	return create_array_with_function(size, create_random_uniform_node);
}

node_t *create_random_gaussian_array(unsigned size) {
	return create_array_with_function(size, create_random_gaussian_node);
}


node_t *forward_pass(node_t *x, node_t *w, node_t *b, node_t *t) {
	/* First layer forward propagation. */
	node_t *out[OUTPUT_SIZE];
	float leak = 0.1;

	for (unsigned j = 0; j < OUTPUT_SIZE; j++) {
		node_t *sum = create_zero_node();
		for (unsigned i = 0; i < INPUT_SIZE; i++) {
			node_t *temp = create_multiplication_node(&x[i], &w[i + j * INPUT_SIZE]);
			sum = create_addition_node(sum, temp);
		}
		sum = create_addition_node(sum, &b[j]);
		out[j] = create_relu_node(sum);
	}

	/* Compute MSE loss. */
	node_t *loss = create_zero_node();

	for (unsigned i = 0; i < OUTPUT_SIZE; i++) {
		/* Create two differences so that there are no cycles in
		 * the resulting stack. If create_multiplication_node(d1, d1)
		 * were to be used, the gradients of d1 would depend on d1. */
		node_t *d1 = create_subtraction_node(out[i], &t[i]);
		node_t *d2 = create_subtraction_node(out[i], &t[i]);
		node_t *temp = create_multiplication_node(d1, d2);
		loss = create_addition_node(loss, temp);
	}

	return loss;
}

void assert_gradient_of_parameter_is_correct(node_t *parameter, node_t *x, node_t *w, node_t *b, node_t *t) {
	const float eps = 1e-3f;
	const float tolerance = 1e-2f;

	float loss_minus, loss_plus;
	unsigned mark = mark_stack();

	/* Forward pass with positive perturbation. */
	{
		parameter->data += eps; /* Insert temporary perturbation. */
		node_t *loss = forward_pass(x, w, b, t);
		loss_plus = loss->data;
		parameter->data -= eps; /* Remove temporary perturbation. */
	} pop_stack_to_mark(mark); /* Clean up forward pass. */

	/* Forward pass with negative perturbation. */
	{
		parameter->data -= eps; /* Insert temporary perturbation. */
		node_t *loss = forward_pass(x, w, b, t);
		loss_minus = loss->data;
		parameter->data += eps; /* Remove temporary perturbation. */
	} pop_stack_to_mark(mark); /* Clean up forward pass. */

	float numerical_gradient = (loss_plus - loss_minus) / (2.0f * eps); /* Centered difference. */

	/* Forward pass without perturbation. */
	float analytic_gradient;
	{
		node_t *loss = forward_pass(x, w, b, t);
		update_gradients();
		analytic_gradient = parameter->grad;
	} pop_stack_to_mark(mark); /* Clean up everything. */

	printf("%e\t%e\t%e\n", analytic_gradient, numerical_gradient, fabsf(analytic_gradient - numerical_gradient));
	// fflush(stdout);
	// ASSERT(fabsf(analytic_gradient - numerical_gradient) < tolerance,
	// "compute_numerical_gradient_of_paramater: numerical and analytic derivatives differ\n");
}

int main(void) {
	srand(time(NULL));

	/* Inputs. */
	node_t *x = create_random_gaussian_array(INPUT_SIZE); /* Input values. Constant. */

	/* Parameters. */
	node_t *w = create_random_uniform_array(INPUT_SIZE * OUTPUT_SIZE); /* Tunable weights. */
	node_t *b = create_constant_array(OUTPUT_SIZE, 4.0f); /* Tunable biases. */

	node_t *t = create_constant_array(OUTPUT_SIZE, 1.0f); /* Target output. */

	/* Training. */
	float learning_rate = 0.05f;
	float eps = 1e-4f;
	for (unsigned step = 0; step < TRAINING_STEPS; step++) {

 		/* All nodes after this point are temporary. */
		unsigned mark = mark_stack();

		/* -------------------------------------------------- */

		/* Test gradient */
		assert_gradient_of_parameter_is_correct(&w[0], x, w, b, t);
		assert_gradient_of_parameter_is_correct(&w[0], x, w, b, t);

		/* -------------------------------------------------- */
		
		/* Layer one forward propagation. */
		node_t *loss = forward_pass(x, w, b, t);

		/* -------------------------------------------------- */

		/* Backpropagation. */
		update_gradients();

		/* Update layer one. */
		for (unsigned j = 0; j < OUTPUT_SIZE; j++) {
			for (unsigned i = 0; i < INPUT_SIZE; i++) {
				w[i + j * INPUT_SIZE].data -= learning_rate * w[i + j * INPUT_SIZE].grad;
			}
			b[j].data -= learning_rate * b[j].grad;
		}

		/* -------------------------------------------------- */

		/* Display status. */
		printf("\x1b[31m[%u/%u]\x1b[0m\n", step, TRAINING_STEPS);
		printf("log(loss): %f\n", loss->data);
		printf("       SS: %u\n", stack.count);
 		
		/* Clean up temporary nodes. */
		pop_stack_to_mark(mark);
	}

	pop_entire_stack();
	return 0;
}
